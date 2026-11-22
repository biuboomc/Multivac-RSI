"""GenAI-Perf profiling of a serving deployment, in the evaluation contract.

Why this is an evaluator and not a contract of its own: ``guidellm`` settled
that, and this row follows it unchanged. ``perf`` is a role in
``library_catalog`` and not a contract in ``adapters.ADAPTER_METHODS``; the
evaluation contract already has the shape a profile needs -- a candidate, a
protocol-fingerprinted target and a receipt of float metrics -- so the
measurement configuration is the target and the deployment under test is the
candidate. As in ``guidellm`` and unlike every non-perf evaluator, the
configured endpoint is the *measured object* rather than the judge, which is
why it lives in the candidate: the receipt's candidate digest has to cover
which deployment produced the number.

What this row needed that ``guidellm`` did not, and what was measured for it
-------------------------------------------------------------------------

``guidellm`` ships ``guidellm mock-server``, so it could measure something
inside its own unit. This image ships no server, so it can only profile an
endpoint somewhere else -- and a leased unit on this cluster sets no proxy
variables at all, which is what made this row wait. Measured on 2026-11-05
from a leased CPU unit (job ``gpnet-probe-20261105-032549-744-50299878``), and
the second half of it corrects the first:

* unproxied, a unit has no egress: an HTTPS request to a public index and a
  bare TCP connect to the deployment's model gateway both time out.
* a unit *does* reach the control host: TCP connects to it succeeded in 0.069s.
* through the proxy the **site profile** names in ``egress_proxy``, a unit has
  full egress: 200 from a public index in 0.626s, and the model gateway
  answered 401 (reached, unkeyed) in 0.932s.

So "a leased unit has no egress" is true only of traffic that is not proxied,
and the fix is not this adapter's: it is the platform's existing configurable
egress path -- the site profile's ``egress_proxy`` field, given to a work unit
by a config fragment that writes ``REPLACE_WITH_EGRESS_PROXY``, which
``scripts/launch_example.py`` substitutes across the whole bound configuration.
``examples/config_fragments/evaluation_web_access.json`` is that fragment for
an evaluator. This row is its first consumer, not its owner: the proxy's value
is a site value and appears in no tracked file, and nothing here knows or cares
what proxy software the deployment runs.

Two upstream facts this bridge is built around, both re-measured on 2026-11-05
inside the pinned digest rather than inherited
-----------------------------------------------------------------------------

**Streaming is endpoint-conditional, not broken.** The inherited claim was that
streaming dies. It dies against *one shape of endpoint*: 0.0.16's
``_extract_openai_chat_text_output`` reads ``data.get("choices", [{}])[0]``
(``llm_profile_data_parser.py:518``), so a stream whose final chunk carries
``usage`` with ``choices: []`` -- what an OpenAI-compatible server sends when
usage is included in the stream -- raises ``IndexError: list index out of
range``, exit 1, and no ``*_genai_perf.json`` is written. Against a server that
does not send that chunk, the same image streamed eight requests at exit 0 and
reported a 154.1ms mean time to first token against a server configured for
150ms. Both halves were measured. So ``stream`` is a target field, not a
disabled branch, and the worker turns that ``IndexError`` into a sentence
naming the chunk rather than letting a traceback stand as the result.

**Non-streaming reports a time to first token that is request latency.** This
is the one that decides what the adapter may publish. Measured twice on two
unrelated endpoints:

===========================  =====================  =====================
measurement                  ``request_latency``    ``time_to_first_token``
===========================  =====================  =====================
stub, non-streaming, avg     311.7153345            311.7153345
stub, non-streaming, p50     301.177148             301.177148
mock server, non-str., avg   464.58457875           464.58457875
mock server, non-str., p50   463.76674249999996     463.76674249999996
mock server, *streaming*     467.776401625          154.137257875
===========================  =====================  =====================

Identical to the last digit without streaming, and a real, different number
with it. **So the streaming-only metrics are refused outright when ``stream``
is false.** Not renamed, and not reported with a note: a number that is
bit-identical to another number is not a second measurement of anything, and a
receipt is read later by someone who will not have this docstring. The
equivalence is recorded here and in the catalog row, where it is a fact about
the library; the receipt carries no field that would restate it as data. This
is the same standard that kept ``requests_total`` out of ``guidellm``: a wrong
number wearing a measurement's clothes is worse than a refusal.

**Output token counts are content only.** 0.0.16 counts the ``content`` field
and nothing else -- ``reasoning_content`` appears nowhere in its parser -- so a
reasoning deployment's decode work is almost invisible to it. Measured against
a stub whose usage block was counted with the same tokenizer the profiler was
given: ``output_sequence_length`` 7.0 against 87 completion tokens, 7 of them
content and 80 reasoning. That is not a wrong number -- it is the right number
for a deployment that returns all of its output as ``content`` -- so it is
offered, but a target that selects an output-token metric has to say
``output_token_counts: "content_only"`` first. The declaration is the point: a
configuration that asks for the metric has stated what it will get.

``api_key`` is refused, for the reason ``guidellm``'s row gives and one more.
GenAI-Perf takes a credential only as ``--header 'Authorization: ...'``, which
puts it in the process list of whatever unit runs it, and there is no file or
environment form. The egress finding above means a keyed remote endpoint is now
*reachable*, so this is a deliberate refusal rather than an untestable one: the
next person who needs it needs a header source that is not argv, and that is a
change to GenAI-Perf or a local relay, not to this file.

The library is never imported here: ``evaluator_runtime.python`` is the
interpreter that has GenAI-Perf and the worker below is handed to it, so this
bridge stays importable on a Host with none of its 70 wheels -- which is also
why the worker re-checks the pinned versions itself.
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

#: The statistics GenAI-Perf's report carries for a distribution metric.
STATISTICS = ("avg", "min", "max", "std", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99")
#: Report keys that are a single number, written by the library as ``{"avg": x}``.
SCALARS = ("request_count", "request_throughput", "output_token_throughput")
#: Report keys that carry the full statistic set and are measured in any mode.
DISTRIBUTIONS = ("request_latency", "input_sequence_length", "output_sequence_length")
#: Report keys that only mean anything with ``stream`` true. Without it,
#: ``time_to_first_token`` is request latency to the last digit -- see this
#: module's docstring -- and the other three are not produced at all.
STREAMING_ONLY = ("time_to_first_token", "time_to_second_token", "inter_token_latency",
                  "output_token_throughput_per_user")
#: Metrics whose value counts only the ``content`` field, so a target has to
#: declare ``output_token_counts`` before it may select one.
CONTENT_ONLY = ("output_sequence_length", "output_token_throughput",
                "output_token_throughput_per_user")
#: The declaration a target makes to select one of those.
CONTENT_ONLY_DECLARATION = "content_only"


def _metric_names(include_streaming: bool) -> tuple[str, ...]:
    names = [f"{name}.avg" for name in SCALARS]
    groups = list(DISTRIBUTIONS) + (list(STREAMING_ONLY) if include_streaming else [])
    for name in groups:
        names.extend(f"{name}.{statistic}" for statistic in STATISTICS)
    return tuple(names)


#: Every metric id this bridge can report, streaming included. A target's
#: selection is checked against this and then against the narrower set its own
#: ``stream`` setting allows, so a streaming-only metric asked for without
#: streaming is refused as a mode error rather than as an unknown name.
REPORTED = _metric_names(include_streaming=True)

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "dependencies", "python", "command", "fingerprint", "timeout_s", "env",
    "genai_perf", "endpoint_type", "requests", "concurrency", "warmup_requests", "data",
    "tokenizer", "stream", "output_token_counts", "reach_timeout_s"})

#: Endpoint types this bridge drives. GenAI-Perf accepts many more; these are
#: the two whose report shape the metric set above was read off, and a name
#: outside them would be a selection nothing here has verified.
ENDPOINT_TYPES = {"chat", "completions"}


class GenaiPerfConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def _runtime(target: Mapping[str, object]) -> Mapping[str, object]:
    runtime = target.get("evaluator_runtime")
    if not isinstance(runtime, Mapping):
        raise EvaluationRuntimeError("target.evaluator_runtime is required")
    return thaw_json(runtime)


def allowed_metrics(runtime: Mapping[str, object]) -> tuple[str, ...]:
    """The metric ids this runtime's own mode permits."""
    return _metric_names(include_streaming=bool(runtime.get("stream", False)))


def protocol_fingerprint(target) -> str:
    runtime = _runtime(target)
    if "api_key" in runtime or "api_key_env" in runtime:
        raise GenaiPerfConfigurationError(
            "genai_perf takes a credential only as --header, which puts it in the process list; "
            "see this module's docstring")
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise GenaiPerfConfigurationError(
            "unknown genai_perf evaluator_runtime fields: " + ", ".join(sorted(unknown)))
    if not isinstance(runtime.get("version"), str) or not runtime["version"].strip():
        raise GenaiPerfConfigurationError("genai_perf version must be explicitly pinned")
    endpoint = runtime.get("endpoint_type", "chat")
    if endpoint not in ENDPOINT_TYPES:
        raise GenaiPerfConfigurationError("genai_perf endpoint_type must be one of "
                                          + ", ".join(sorted(ENDPOINT_TYPES)))
    for name, minimum in (("requests", 1), ("concurrency", 1), ("warmup_requests", 0)):
        value = runtime.get(name, {"requests": None, "concurrency": 1, "warmup_requests": 0}[name])
        if type(value) is not int or value < minimum:
            raise GenaiPerfConfigurationError(
                f"{name} must be an integer of at least {minimum}: a profile with no request "
                "budget has no end")
    data = runtime.get("data") or {}
    if (not isinstance(data, Mapping) or set(data) - {"prompt_tokens", "output_tokens"}
            or any(type(data.get(name)) is not int or data[name] < 1
                   for name in ("prompt_tokens", "output_tokens"))):
        raise GenaiPerfConfigurationError(
            "data takes prompt_tokens and output_tokens, both positive integers: the synthetic "
            "workload is the measurement's own definition")
    tokenizer = runtime.get("tokenizer")
    if not isinstance(tokenizer, str) or not tokenizer.startswith("/"):
        raise GenaiPerfConfigurationError(
            "tokenizer must be an absolute path to a local checkpoint: a bare name would be "
            "fetched from the Hub, and the sequence lengths would be a stand-in tokenizer's")
    if not isinstance(runtime.get("stream", False), bool):
        raise GenaiPerfConfigurationError("stream must be true or false")
    counts = runtime.get("output_token_counts")
    if counts is not None and counts != CONTENT_ONLY_DECLARATION:
        raise GenaiPerfConfigurationError(
            "output_token_counts, when set, must be " + repr(CONTENT_ONLY_DECLARATION)
            + ": genai_perf counts the content field only")
    reach = runtime.get("reach_timeout_s", 30)
    if type(reach) is not int or reach < 1:
        raise GenaiPerfConfigurationError("reach_timeout_s must be a positive integer")
    pins = runtime.get("dependencies") or {}
    if not pins:
        raise GenaiPerfConfigurationError(
            "dependencies must pin at least the library's own version: the receipt's record of "
            "what ran is read back from them inside the run, and an empty pin set records nothing")
    if not isinstance(pins, Mapping) or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str)
            or not value.strip() for key, value in pins.items()):
        raise GenaiPerfConfigurationError("dependency pins must be explicit strings")
    if pins.get("genai-perf", runtime["version"]) != runtime["version"]:
        raise GenaiPerfConfigurationError("genai_perf version declarations conflict")
    body = {
        "worker": _WORKER,
        "version": runtime["version"],
        "endpoint_type": endpoint,
        "requests": runtime["requests"],
        "concurrency": runtime.get("concurrency", 1),
        "warmup_requests": runtime.get("warmup_requests", 0),
        "data": {name: data[name] for name in ("prompt_tokens", "output_tokens")},
        "tokenizer": tokenizer,
        "stream": bool(runtime.get("stream", False)),
        "output_token_counts": counts,
        "dependencies": {**pins, "genai-perf": runtime["version"]},
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_deployment(path) -> Mapping[str, object]:
    """The candidate: which deployment this profile measured.

    A profile's number is meaningless without it, so it is the candidate rather
    than configuration, and the receipt's candidate digest covers it. Only one
    kind exists here. A deployment this same run holds -- one unit serving and
    another measuring -- is the dynamic case, and it needs a way to hand one
    lease's address to another that the evaluation contract does not have; the
    owner deferred it when approving the static form first.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise GenaiPerfConfigurationError(
            "the deployment under test must be a JSON document") from None
    deployment = payload.get("deployment") if isinstance(payload, Mapping) else None
    if (not isinstance(payload, Mapping) or set(payload) != {"deployment"}
            or not isinstance(deployment, Mapping)):
        raise GenaiPerfConfigurationError("the candidate must be {'deployment': {...}}")
    if deployment.get("kind") != "static":
        raise GenaiPerfConfigurationError(
            "deployment kind must be static: an endpoint named in configuration")
    if (set(deployment) - {"kind", "model", "base_url", "served_by"}
            or not isinstance(deployment.get("base_url"), str)
            or not deployment["base_url"].startswith(("http://", "https://"))):
        raise GenaiPerfConfigurationError(
            "a static deployment names a model and an http base_url, and may say what serves it")
    if not isinstance(deployment.get("model"), str) or not deployment["model"].strip():
        raise GenaiPerfConfigurationError("the deployment must name the model it serves")
    return deployment


_WORKER = '''import glob,json,os,subprocess,sys,time,urllib.request
from importlib.metadata import version


def reachable(base,seconds):
    """/v1/models through whatever proxy the environment configures, or none."""
    deadline=time.time()+seconds
    last=''
    while time.time()<deadline:
        try:
            with urllib.request.urlopen(base+'/models',timeout=5) as answer:
                if answer.status==200:return True,''
        except Exception as error:
            last=type(error).__name__;time.sleep(0.5)
    return False,last


def statistic(report,metric,name):
    node=report.get(metric)
    if not isinstance(node,dict) or name not in node:
        raise RuntimeError('genai_perf report carries no '+metric+'.'+name)
    value=node[name]
    if isinstance(value,bool) or not isinstance(value,(int,float)):
        raise RuntimeError('genai_perf report value at '+metric+'.'+name
                           +' is not a number: '+repr(value)[:60])
    return float(value)


def main():
    target=json.loads(open(sys.argv[1],encoding='utf-8').read())
    deployment=json.loads(open(sys.argv[2],encoding='utf-8').read())['deployment']
    receipt_path=sys.argv[3];run_dir=sys.argv[4]
    runtime=target['evaluator_runtime']
    pins=runtime.get('dependencies') or {}
    observed={name:version(name) for name in pins}
    if observed!=pins:
        raise RuntimeError('genai_perf dependency version differs: '+json.dumps(observed,sort_keys=True))
    cli=runtime.get('genai_perf') or '/usr/local/bin/genai-perf'
    base=deployment['base_url'].rstrip('/')
    ok,why=reachable(base,int(runtime.get('reach_timeout_s',30) or 30))
    if not ok:
        raise RuntimeError('the deployment under test did not answer '+base+'/models ('+why+'). A '
                           'leased unit reaches nothing off this cluster unless the configuration '
                           'gives it the proxy; see evaluator_runtime.env')
    # genai-perf takes host:port, and derives /v1 itself from the endpoint type.
    url=base.split('://',1)[1]
    if url.endswith('/v1'):url=url[:-3]
    url=url.rstrip('/')
    data=runtime['data'];stream=bool(runtime.get('stream',False))
    artifacts=run_dir+'/genai-perf'
    argv=[cli,'profile','-m',deployment['model'],
          '--endpoint-type',runtime.get('endpoint_type','chat'),'--url',url,
          '--tokenizer',runtime['tokenizer'],
          '--synthetic-input-tokens-mean',str(data['prompt_tokens']),
          '--output-tokens-mean',str(data['output_tokens']),
          '--request-count',str(runtime['requests']),
          '--concurrency',str(runtime.get('concurrency',1)),
          '--warmup-request-count',str(runtime.get('warmup_requests',0)),
          '--artifact-dir',artifacts,'--profile-export-file','profile.json']
    if stream:argv.append('--streaming')
    done=subprocess.run(argv,cwd=run_dir,capture_output=True,text=True)
    output=(done.stderr or '')+(done.stdout or '')
    if done.returncode!=0:
        hint=''
        if 'llm_profile_data_parser' in output and 'IndexError' in output:
            hint=(' -- this is genai_perf 0.0.16 reading choices[0] of every streamed chunk, and '
                  'this deployment ends its stream with a usage-only chunk whose choices are '
                  'empty. It is the endpoint shape, not the request: the same image streams a '
                  'deployment that does not send that chunk. Profile it without stream, which '
                  'costs the streaming metrics, or do not profile this deployment.')
        raise RuntimeError('genai_perf profile exited %d: %s%s'%(done.returncode,output[-1200:],hint))
    found=sorted(glob.glob(artifacts+'/**/*genai_perf.json',recursive=True))
    if len(found)!=1:
        raise RuntimeError('genai_perf wrote %d reports under %s; this contract drives one profile'
                           %(len(found),artifacts))
    report=json.loads(open(found[0],encoding='utf-8').read())
    measured={}
    for name in target['metric_ids']:
        metric,_,which=name.rpartition('.')
        measured[name]=statistic(report,metric,which)
    count=measured.get('request_count.avg')
    if count is not None and count<float(runtime['requests']):
        raise RuntimeError('genai_perf profiled %r of the %d requests asked for, so the report is '
                           'not the measurement this target declared'%(count,runtime['requests']))
    body={'evaluator_fingerprint':runtime['fingerprint'],
          'model_fingerprint':target.get('execution_context',{}).get('candidate_sha256'),
          'metrics':measured,
          'deployment':{'kind':deployment['kind'],'model':deployment['model'],
                        'measured':deployment['base_url'],
                        'served_by':deployment.get('served_by')},
          'profile':{'endpoint_type':runtime.get('endpoint_type','chat'),
                     'requests':runtime['requests'],
                     'concurrency':runtime.get('concurrency',1),
                     'warmup_requests':runtime.get('warmup_requests',0),
                     'prompt_tokens':data['prompt_tokens'],'output_tokens':data['output_tokens'],
                     'stream':stream,'tokenizer':runtime['tokenizer'],
                     # Names, never values, and observed rather than inferred:
                     # "which proxy variables were set in the environment this
                     # profile ran in". Whether the configuration is what set
                     # them is not something this worker can see, so it does not
                     # claim it -- a Host shell with its own proxy would make a
                     # `proxied: true` a guess wearing a measurement's clothes.
                     'proxy_env':sorted(name for name in os.environ
                                        if name.lower() in ('http_proxy','https_proxy',
                                                            'all_proxy'))},
          # No separate genai_perf_version field: it would be whatever
          # `dependencies` happened to pin, and null when it pinned nothing --
          # the null-field problem guidellm's requests_total was removed for.
          # dependency_versions is the whole set, read back by
          # importlib.metadata inside the run, and the pins are required.
          'dependency_versions':observed}
    open(receipt_path,'w',encoding='utf-8').write(
        json.dumps(body,ensure_ascii=False,allow_nan=False,indent=1)+chr(10))


if __name__=='__main__':
    main()
'''


class GenaiPerfProfileAdapter(CommandEvaluationAdapter):
    """GenAI-Perf driven against one named endpoint, reporting its own numbers."""

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "GenaiPerfProfileAdapter":
        runtime = _runtime(target)
        expected = protocol_fingerprint(target)
        if runtime.get("fingerprint") != expected:
            raise EvaluationRuntimeError("genai_perf evaluator protocol fingerprint differs")
        declared = [metric["id"] for metric in target.get("metrics", ())
                    if isinstance(metric, Mapping) and metric.get("id")]
        if not declared:
            raise EvaluationRuntimeError("genai_perf target must select metrics")
        unknown = [name for name in declared if name not in REPORTED]
        if unknown:
            raise EvaluationRuntimeError(
                "genai_perf does not report " + ", ".join(sorted(unknown)))
        permitted = allowed_metrics(runtime)
        refused = [name for name in declared if name not in permitted]
        if refused:
            raise EvaluationRuntimeError(
                "without stream, genai_perf's time_to_first_token is request latency to the last "
                "digit and the other streaming metrics are not produced, so these are refused "
                "rather than published: " + ", ".join(sorted(refused)))
        if (runtime.get("output_token_counts") != CONTENT_ONLY_DECLARATION
                and any(name.split(".")[0] in CONTENT_ONLY for name in declared)):
            raise EvaluationRuntimeError(
                "genai_perf counts the content field only, so a reasoning deployment's decode work "
                "is mostly invisible to it; a target selecting an output-token metric must declare "
                "output_token_counts = " + repr(CONTENT_ONLY_DECLARATION))
        timeout = runtime.get("timeout_s", 1800)
        if type(timeout) is not int or timeout < 1:
            raise EvaluationRuntimeError("genai_perf timeout must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise EvaluationRuntimeError("env must map nonempty names to strings")
        command = runtime.get("command")
        if command is None:
            command = (str(runtime.get("python") or sys.executable), "-c", _WORKER,
                       "{target}", "{candidate}", "{receipt}", "{run_dir}")
        return cls(name="genai_perf", evaluator_fingerprint=expected,
                   command=tuple(str(token) for token in command),
                   timeout_s=timeout,
                   env={str(key): str(value) for key, value in environment.items()})

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        """Write the target the worker reads, with the metric names resolved.

        The worker is handed the selected names rather than reading the target's
        metric list itself, so the set it extracts is the set ``from_target``
        already checked against ``REPORTED`` and against this mode.
        """
        prepared = dict(thaw_json(target))
        prepared["metric_ids"] = [metric["id"] for metric in target.get("metrics", ())
                                  if isinstance(metric, Mapping) and metric.get("id")]
        return super().prepare(prepared, run_dir=run_dir)

    def score(self, candidate, target, *, run_dir):
        if protocol_fingerprint(target) != self.evaluator_fingerprint:
            raise EvaluationRuntimeError("genai_perf protected protocol changed")
        read_deployment(candidate)
        runtime = _runtime(target)
        if not Path(str(runtime["tokenizer"])).is_dir():
            raise EvaluationRuntimeError(
                "the tokenizer path " + str(runtime["tokenizer"]) + " is not a directory here")
        path = Path(candidate)
        if path.is_symlink() or not path.is_file():
            raise GenaiPerfConfigurationError(
                "the deployment under test must be a frozen regular file")
        frozen = target.get("execution_context", {}).get("candidate_sha256")
        if frozen is not None and frozen != payload_digest(kind="code", answers={}, path=path):
            raise EvaluationRuntimeError(
                "the deployment under test differs from the frozen submission")
        return super().score(candidate, target, run_dir=run_dir)
