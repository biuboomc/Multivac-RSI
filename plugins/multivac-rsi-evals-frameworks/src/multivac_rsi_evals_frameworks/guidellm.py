"""GuideLLM load measurement of a serving deployment, in the evaluation contract.

Why this is an evaluator and not a contract of its own. ``perf`` is a role in
``library_catalog`` and not a contract in ``adapters.ADAPTER_METHODS``, and the
platform owner's decision was that whether a perf number counts is a matter of
configuration rather than a new mechanism. The evaluation contract already has
the shape this needs: a candidate, a protocol-fingerprinted target, and a
receipt of float metrics. So a load profile is a target, the deployment under
test is the candidate, and req/s and TTFT are metrics like any others.

One thing here is genuinely unlike every other evaluator, and it is worth
naming because it inverts the usual direction. In ``deepeval`` the configured
endpoint is the *judge*: it scores the candidate, and the candidate is a frozen
file of cases. Here the endpoint is the *measured object*. That is why the
endpoint lives in the candidate rather than in ``evaluator_runtime``: what was
measured has to be what the candidate digest covers, or a receipt cannot say
which deployment produced the number. The target holds the load profile, so a
fingerprint change means the load changed and a candidate change means the
deployment changed, and the two cannot be confused.

The library is never imported here. ``evaluator_runtime.python`` is the
interpreter that has GuideLLM, and the worker below is handed to it, so this
bridge stays importable on a Host with none of GuideLLM's 86 wheels -- which
is also why the worker re-checks the pinned versions itself.

Two deployment kinds, and the asymmetry between them is a measured fact about
this deployment rather than a preference:

``guidellm_mock_server`` starts GuideLLM's own
``guidellm mock-server`` inside the unit and measures that. It is not a stand-in
for a real server in the sense of being fake: it is an OpenAI-compatible server
the library ships for exactly this purpose, with configurable TTFT, inter-token
latency and output length, so the numbers measure the harness and the transport
honestly and are reproducible. It exists here because it is the only measured
object a leased unit on this cluster can actually reach -- see below.

``static`` measures an endpoint named by the candidate. A leased unit here has
no egress **of its own**: measured on 2026-11-04 inside both perf images, a unit
has no proxy variables, a direct request to the configured gateway raises
URLError and a bare TCP connect to it times out.

That was first written here as "no egress at all", and on 2026-11-05 the
``genai_perf`` row measured the rest of it, which makes the stronger claim
wrong. The same kind of unit reaches the control host in 0.069s, and through the
proxy the site profile names in ``egress_proxy`` it reached a public index (200)
and the model gateway (401, unkeyed). So a remote endpoint *is* reachable from a
unit when the run configuration names a proxy for it:
``evaluator_runtime.env`` is where that arrives,
``overrides.evaluation.evaluator_env`` is how a run sets it, and
``examples/config_fragments/evaluation_web_access.json`` is the fragment. This
kind is therefore not restricted to the same unit. What this row measures is
still its own mock server, because that is reproducible and keyless, not because
nothing else can be reached -- and a model we serve ourselves is still the thing
both perf rows have never been pointed at.

``api_key`` is refused, and unlike ``deepeval`` this is not merely about keeping
a key out of the run tree. GuideLLM takes the key as a backend field, so the
only ways to supply one are a command line, which puts it in the process list,
or a scenario file, whose schema nothing here has verified. An unverified
scenario writer could not be driven on this cluster either, because a keyed
endpoint is remote and a unit has no route to one, so it would be written and
never driven. The next person who needs it has the measurement above to start
from rather than code nobody ran.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Mapping

from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError
from multivac_rsi.monitor import payload_digest

#: Metrics this bridge will report, as ``<report metric>.<status>.<statistic>``
#: plus the four request counts the report always carries. A target declares a
#: subset; anything else is a configuration error rather than a missing key at
#: the end of a benchmark.
#: ``requests_total`` is deliberately absent. The report's request breakdown
#: carries ``successful``, ``errored`` and ``incomplete`` as lists and leaves
#: ``total`` null, so a total asked for here would have been reported as 0.0 --
#: a wrong number that looks like a measurement, which is worse than a refusal.
REPORTED = (
    "requests_successful", "requests_errored", "requests_incomplete",
    "requests_per_second.successful.mean",
    "request_latency.successful.mean", "request_latency.successful.median",
    "inter_token_latency_ms.successful.mean", "inter_token_latency_ms.successful.median",
    "time_to_first_token_ms.successful.mean", "time_to_first_token_ms.successful.median",
    "time_per_output_token_ms.successful.mean",
    "output_tokens_per_second.successful.mean", "prompt_tokens_per_second.successful.mean",
    "output_token_count.successful.mean", "prompt_token_count.successful.mean",
    "total_token_count.successful.mean",
    "request_concurrency.successful.mean",
)

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "dependencies", "python", "command", "fingerprint", "timeout_s", "env",
    "guidellm", "profile", "requests", "data", "tokenizer", "seed", "stream",
    "reach_timeout_s"})

#: Load profiles this bridge drives. Each one is a GuideLLM ``--profile kind=``
#: whose only knob here is the stream count, which keeps the target readable;
#: the sweeping profiles take a list and are a different contract.
PROFILES = {"concurrent", "synchronous", "throughput"}


class GuidellmConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def _runtime(target: Mapping[str, object]) -> Mapping[str, object]:
    runtime = target.get("evaluator_runtime")
    if not isinstance(runtime, Mapping):
        raise EvaluationRuntimeError("target.evaluator_runtime is required")
    return thaw_json(runtime)


def protocol_fingerprint(target) -> str:
    runtime = _runtime(target)
    if "api_key" in runtime or "api_key_env" in runtime:
        raise GuidellmConfigurationError(
            "guidellm takes the key as a backend field, so it would reach either the process "
            "list or an unverified scenario file; see this module's docstring")
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise GuidellmConfigurationError(
            "unknown guidellm evaluator_runtime fields: " + ", ".join(sorted(unknown)))
    if not isinstance(runtime.get("version"), str) or not runtime["version"].strip():
        raise GuidellmConfigurationError("guidellm version must be explicitly pinned")
    profile = runtime.get("profile") or {}
    if not isinstance(profile, Mapping) or set(profile) - {"kind", "streams"}:
        raise GuidellmConfigurationError("profile takes a kind and a stream count")
    if profile.get("kind", "concurrent") not in PROFILES:
        raise GuidellmConfigurationError("guidellm profile kind must be one of "
                                         + ", ".join(sorted(PROFILES)))
    streams = profile.get("streams", 1)
    if type(streams) is not int or streams < 1:
        raise GuidellmConfigurationError("profile streams must be a positive integer")
    count = runtime.get("requests")
    if type(count) is not int or count < 1:
        raise GuidellmConfigurationError("requests must be a positive integer: a load run with "
                                         "no request budget has no end")
    data = runtime.get("data") or {}
    if (not isinstance(data, Mapping) or set(data) - {"prompt_tokens", "output_tokens"}
            or any(type(data.get(name)) is not int or data[name] < 1
                   for name in ("prompt_tokens", "output_tokens"))):
        raise GuidellmConfigurationError(
            "data takes prompt_tokens and output_tokens, both positive integers: the synthetic "
            "workload is the measurement's own definition")
    tokenizer = runtime.get("tokenizer")
    if not isinstance(tokenizer, str) or not tokenizer.startswith("/"):
        raise GuidellmConfigurationError(
            "tokenizer must be an absolute path to a local checkpoint: a bare name would be "
            "fetched from the Hub, and the token counts would be a stand-in tokenizer's")
    seed = runtime.get("seed", 42)
    if type(seed) is not int:
        raise GuidellmConfigurationError("seed must be an integer")
    if not isinstance(runtime.get("stream", True), bool):
        raise GuidellmConfigurationError("stream must be true or false")
    reach = runtime.get("reach_timeout_s", 30)
    if type(reach) is not int or reach < 1:
        raise GuidellmConfigurationError("reach_timeout_s must be a positive integer")
    pins = runtime.get("dependencies") or {}
    if not isinstance(pins, Mapping) or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str)
            or not value.strip() for key, value in pins.items()):
        raise GuidellmConfigurationError("dependency pins must be explicit strings")
    if pins.get("guidellm", runtime["version"]) != runtime["version"]:
        raise GuidellmConfigurationError("guidellm version declarations conflict")
    body = {
        "worker": _WORKER,
        "version": runtime["version"],
        "profile": {"kind": profile.get("kind", "concurrent"), "streams": streams},
        "requests": count,
        "data": {name: data[name] for name in ("prompt_tokens", "output_tokens")},
        "tokenizer": tokenizer,
        "seed": seed,
        "stream": bool(runtime.get("stream", True)),
        "dependencies": {**pins, "guidellm": runtime["version"]},
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_deployment(path) -> Mapping[str, object]:
    """The candidate: which deployment this run measured.

    A load generator's number is meaningless without it, so it is the candidate
    rather than configuration, and the receipt's candidate digest covers it.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise GuidellmConfigurationError("the deployment under test must be a JSON document") from None
    deployment = payload.get("deployment") if isinstance(payload, Mapping) else None
    if not isinstance(payload, Mapping) or set(payload) != {"deployment"} or not isinstance(deployment, Mapping):
        raise GuidellmConfigurationError("the candidate must be {'deployment': {...}}")
    kind = deployment.get("kind")
    if kind == "static":
        if (set(deployment) - {"kind", "model", "base_url", "served_by"}
                or not isinstance(deployment.get("base_url"), str)
                or not deployment["base_url"].startswith(("http://", "https://"))):
            raise GuidellmConfigurationError(
                "a static deployment names a model and an http base_url, and may say what serves it")
    elif kind == "guidellm_mock_server":
        mock = deployment.get("mock_server") or {}
        if (set(deployment) - {"kind", "model", "mock_server"} or not isinstance(mock, Mapping)
                or set(mock) - {"ttft_ms", "itl_ms", "output_tokens", "request_latency"}
                or any(not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0
                       for value in mock.values())):
            raise GuidellmConfigurationError(
                "a mock-server deployment takes ttft_ms, itl_ms, output_tokens and request_latency")
    else:
        raise GuidellmConfigurationError(
            "deployment kind must be static or guidellm_mock_server")
    if not isinstance(deployment.get("model"), str) or not deployment["model"].strip():
        raise GuidellmConfigurationError("the deployment must name the model it serves")
    return deployment


_WORKER = '''import json,socket,subprocess,sys,time,urllib.request
from importlib.metadata import version


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0));return probe.getsockname()[1]


def reachable(base,seconds):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline=time.time()+seconds
    while time.time()<deadline:
        try:
            with opener.open(base+'/v1/models',timeout=3) as answer:
                if answer.status==200:return True
        except Exception:time.sleep(0.5)
    return False


def summary(report,path):
    """<metric>.<status>.<statistic> out of the report, or a clear failure."""
    node=report
    for part in path.split('.'):
        if not isinstance(node,dict) or part not in node:
            raise RuntimeError('guidellm report carries no '+path)
        node=node[part]
    if isinstance(node,bool) or not isinstance(node,(int,float)):
        raise RuntimeError('guidellm report value at '+path+' is not a number: '+repr(node)[:60])
    return float(node)


def main():
    target=json.loads(open(sys.argv[1],encoding='utf-8').read())
    deployment=json.loads(open(sys.argv[2],encoding='utf-8').read())['deployment']
    receipt_path=sys.argv[3];run_dir=sys.argv[4]
    runtime=target['evaluator_runtime']
    pins=runtime.get('dependencies') or {}
    observed={name:version(name) for name in pins}
    if observed!=pins:
        raise RuntimeError('guidellm dependency version differs: '+json.dumps(observed,sort_keys=True))
    cli=runtime.get('guidellm') or '/usr/local/bin/guidellm'
    mock=None
    try:
        if deployment['kind']=='guidellm_mock_server':
            port=free_port();base='http://127.0.0.1:%d'%port
            options=deployment.get('mock_server') or {}
            argv=[cli,'mock-server','--host','127.0.0.1','--port',str(port),
                  '--model',deployment['model']]
            for name,flag in (('ttft_ms','--ttft-ms'),('itl_ms','--itl-ms'),
                              ('output_tokens','--output-tokens'),
                              ('request_latency','--request-latency')):
                if name in options:argv+=[flag,repr(options[name])]
            mock=subprocess.Popen(argv,stdout=open(run_dir+'/mock-server.log','w'),
                                  stderr=subprocess.STDOUT)
            if not reachable(base,120):
                raise RuntimeError('guidellm mock-server did not answer /v1/models')
        else:
            base=deployment['base_url'].rstrip('/')
            if not reachable(base,int(runtime.get('reach_timeout_s',30) or 30)):
                raise RuntimeError('the deployment under test did not answer '+base+'/v1/models'
                                   '; a leased unit here has no egress')
        profile=runtime.get('profile') or {}
        data=runtime['data']
        report_path=run_dir+'/guidellm-report.json'
        argv=[cli,'run',
              '--backend','kind=openai_http,target=%s,model=%s,stream=%s'
              %(base,deployment['model'],'true' if runtime.get('stream',True) else 'false'),
              '--profile','kind=%s,streams=%d'%(profile.get('kind','concurrent'),
                                                profile.get('streams',1)),
              '--constraint','kind=max_requests,count=%d'%runtime['requests'],
              '--tokenizer','kind=huggingface_auto,model=%s'%runtime['tokenizer'],
              '--data','kind=synthetic_text,prompt_tokens=%d,output_tokens=%d'
              %(data['prompt_tokens'],data['output_tokens']),
              '--seed','kind=static,value=%d'%runtime.get('seed',42),
              '--output','kind=json,path=%s'%report_path,
              '--disable-console-interactive']
        done=subprocess.run(argv,capture_output=True,text=True)
        if done.returncode!=0:
            raise RuntimeError('guidellm run exited %d: %s'
                               %(done.returncode,(done.stderr or done.stdout)[-1200:]))
        report=json.loads(open(report_path,encoding='utf-8').read())
        benchmarks=report.get('benchmarks')
        if not isinstance(benchmarks,list) or len(benchmarks)!=1:
            raise RuntimeError('guidellm reported %s benchmarks; this contract drives one'
                               %(len(benchmarks) if isinstance(benchmarks,list) else 'no'))
        benchmark=benchmarks[0]
        counts=benchmark.get('requests') or {}
        if not isinstance(counts,dict) or 'successful' not in counts:
            raise RuntimeError('guidellm report carries no request breakdown')
        measured={}
        for name in target['metric_ids']:
            if name.startswith('requests_') and '.' not in name:
                status=name.split('_',1)[1]
                rows=counts.get(status)
                if not isinstance(rows,list):
                    raise RuntimeError('guidellm report carries no list of '+status+' requests; '
                                       'it is '+type(rows).__name__+', and counting that as a '
                                       'number would invent one')
                measured[name]=float(len(rows))
            else:
                measured[name]=summary(benchmark['metrics'],name)
        if measured.get('requests_successful',1.0)<1.0:
            raise RuntimeError('guidellm completed no successful request, so there is nothing measured')
        if measured.get('requests_errored',0.0)>0.0:
            raise RuntimeError('guidellm reported %d errored requests; a load measurement with '
                               'errors in it is a different number'%measured['requests_errored'])
        body={'evaluator_fingerprint':runtime['fingerprint'],
              'model_fingerprint':target.get('execution_context',{}).get('candidate_sha256'),
              'metrics':measured,
              'deployment':{'kind':deployment['kind'],'model':deployment['model'],
                            'measured':base if deployment['kind']=='guidellm_mock_server' else
                            deployment['base_url']},
              'load':{'profile':profile.get('kind','concurrent'),
                      'streams':profile.get('streams',1),'requests':runtime['requests'],
                      'prompt_tokens':data['prompt_tokens'],'output_tokens':data['output_tokens'],
                      'stream':bool(runtime.get('stream',True)),
                      'tokenizer':runtime['tokenizer']},
              'guidellm_version':report.get('metadata',{}).get('guidellm_version'),
              'dependency_versions':observed}
    finally:
        if mock is not None:
            mock.terminate()
            try:mock.wait(timeout=60)
            except Exception:mock.kill()
    open(receipt_path,'w',encoding='utf-8').write(
        json.dumps(body,ensure_ascii=False,allow_nan=False,indent=1)+chr(10))


if __name__=='__main__':
    main()
'''


class GuidellmPerfAdapter(CommandEvaluationAdapter):
    """GuideLLM driven against one deployment, reporting its own measurements."""

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "GuidellmPerfAdapter":
        runtime = _runtime(target)
        expected = protocol_fingerprint(target)
        if runtime.get("fingerprint") != expected:
            raise EvaluationRuntimeError("guidellm evaluator protocol fingerprint differs")
        declared = [metric["id"] for metric in target.get("metrics", ())
                    if isinstance(metric, Mapping) and metric.get("id")]
        if not declared:
            raise EvaluationRuntimeError("guidellm target must select metrics")
        unknown = [name for name in declared if name not in REPORTED]
        if unknown:
            raise EvaluationRuntimeError(
                "guidellm reports " + ", ".join(REPORTED) + "; target asks for "
                + ", ".join(sorted(unknown)))
        timeout = runtime.get("timeout_s", 1800)
        if type(timeout) is not int or timeout < 1:
            raise EvaluationRuntimeError("guidellm timeout must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise EvaluationRuntimeError("env must map nonempty names to strings")
        command = runtime.get("command")
        if command is None:
            command = (str(runtime.get("python") or sys.executable), "-c", _WORKER,
                       "{target}", "{candidate}", "{receipt}", "{run_dir}")
        return cls(name="guidellm", evaluator_fingerprint=expected,
                   command=tuple(str(token) for token in command),
                   timeout_s=timeout,
                   env={str(key): str(value) for key, value in environment.items()})

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        """Write the target the worker reads, with the metric names resolved.

        The worker is handed the selected names rather than reading the
        target's metric list itself, so the set it extracts is the set
        ``from_target`` already checked against ``REPORTED``.
        """
        prepared = dict(thaw_json(target))
        prepared["metric_ids"] = [metric["id"] for metric in target.get("metrics", ())
                                  if isinstance(metric, Mapping) and metric.get("id")]
        return super().prepare(prepared, run_dir=run_dir)

    def score(self, candidate, target, *, run_dir):
        if protocol_fingerprint(target) != self.evaluator_fingerprint:
            raise EvaluationRuntimeError("guidellm protected protocol changed")
        read_deployment(candidate)
        runtime = _runtime(target)
        if not Path(str(runtime["tokenizer"])).is_dir():
            raise EvaluationRuntimeError(
                "the tokenizer path " + str(runtime["tokenizer"]) + " is not a directory here")
        path = Path(candidate)
        if path.is_symlink() or not path.is_file():
            raise GuidellmConfigurationError(
                "the deployment under test must be a frozen regular file")
        frozen = target.get("execution_context", {}).get("candidate_sha256")
        if frozen is not None and frozen != payload_digest(kind="code", answers={}, path=path):
            raise EvaluationRuntimeError(
                "the deployment under test differs from the frozen submission")
        return super().score(candidate, target, run_dir=run_dir)
