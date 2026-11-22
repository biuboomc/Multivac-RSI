"""The GenAI-Perf profiling bridge's contract, with the CLI stubbed.

The real numbers this bridge exists for come out of GenAI-Perf itself and are
in the catalog row with the job that produced them. These cover everything that
does not need the library: the configuration refusals, the candidate -- which
here is the deployment under test rather than a model -- the worker's own
dependency check, the two modes, and the one refusal this bridge has that
``guidellm`` does not.

That refusal is the reason to read this file. GenAI-Perf reports a
``time_to_first_token`` without streaming, and it is request latency to the last
digit -- measured twice, on two unrelated endpoints, and written into the
catalog row. ``test_the_streaming_metrics_are_refused_without_streaming`` and
``test_a_non_streaming_ttft_would_have_been_request_latency`` are the two tests
that would start failing if someone made that metric selectable again, and the
second one reproduces the equality with the stub so the reason is in the suite
rather than only in prose.

The stub is an executable rather than a monkeypatch because the worker runs in
a separate interpreter, which is the point of it. A real HTTP server runs in a
thread for the reachability check, so it is exercised rather than skipped.
"""
import http.server
import json
from importlib.metadata import version
from pathlib import Path
import stat
import sys
import threading

import pytest

from loopback_ports import a_port_nothing_listens_on, serve_on_a_port_of_its_own

from multivac_rsi.evaluation_runtime import (EvaluationRuntimeError,
                                        default_evaluation_registry,
                                        evaluation_adapter_from_config)
from multivac_rsi_evals_frameworks.genai_perf import (CONTENT_ONLY, GenaiPerfConfigurationError,
                                           GenaiPerfProfileAdapter, REPORTED, STREAMING_ONLY,
                                           allowed_metrics, protocol_fingerprint,
                                           read_deployment)

#: A pin the worker can actually check: a distribution this test run has.
PINNED = {"pytest": version("pytest")}

#: What the non-streaming tests ask for: a count, a rate, a latency and a
#: sequence length, so one run covers every shape the report has.
ASKED = ("request_count.avg", "request_throughput.avg", "request_latency.avg",
         "request_latency.p50", "input_sequence_length.avg")

STUB = '''#!/usr/bin/env python3
"""A genai-perf whose report has the real one's shape and no profile in it."""
import json, os, sys

argv = sys.argv[1:]
assert argv[0] == "profile", argv
options = {}
for index in range(1, len(argv) - 1):
    if argv[index].startswith("--"):
        options.setdefault(argv[index], []).append(argv[index + 1])
flags = {item for item in argv if item.startswith("--") and item not in options}

one = lambda name: options[name][0]
assert one("--endpoint-type") in ("chat", "completions"), argv
assert os.path.isdir(one("--tokenizer")), one("--tokenizer")
assert "://" not in one("--url"), "genai-perf takes host:port, not a URL"
count = int(one("--request-count"))
prompt_tokens = float(one("--synthetic-input-tokens-mean"))
output_tokens = float(one("--output-tokens-mean"))
concurrency = float(one("--concurrency"))
streaming = "--streaming" in flags

if os.environ.get("RSI_STUB_STREAM_INDEXERROR") and streaming:
    sys.stderr.write(
        'Traceback (most recent call last):\\n'
        '  File ".../genai_perf/profile_data_parser/llm_profile_data_parser.py", line 518,'
        ' in _extract_openai_chat_text_output\\n'
        '    completions = data.get("choices", [{}])[0]\\n'
        'IndexError: list index out of range\\n')
    sys.exit(1)

# The latency every mode measures. Without streaming the real library reports
# this same number again as time_to_first_token; this stub does the same, and
# the adapter must never let a target select it.
latency = 100.0 * concurrency


def spread(mean):
    body = {"unit": "ms", "avg": mean, "min": mean, "max": mean, "std": 0.0}
    for name in ("p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"):
        body[name] = mean
    return body


nan = os.environ.get("RSI_STUB_NAN")
report = {
    "request_count": {"unit": "count", "avg": float(os.environ.get("RSI_STUB_COUNT", count))},
    "request_throughput": {"unit": "requests/sec", "avg": 1000.0 / latency},
    "output_token_throughput": {"unit": "tokens/sec", "avg": output_tokens * 2},
    "request_latency": spread(nan if nan else latency),
    "input_sequence_length": spread(prompt_tokens),
    "output_sequence_length": spread(output_tokens),
}
if streaming:
    report["time_to_first_token"] = spread(latency / 4)
    report["time_to_second_token"] = spread(10.0)
    report["inter_token_latency"] = spread(12.0)
    report["output_token_throughput_per_user"] = spread(output_tokens * 3)
else:
    # Exactly what 0.0.16 does, and the whole reason for this bridge's refusal.
    report["time_to_first_token"] = spread(latency)

if os.environ.get("RSI_STUB_DROP"):
    report.pop(os.environ["RSI_STUB_DROP"], None)

folder = os.path.join(one("--artifact-dir"), "a-model-openai-chat-concurrency1")
os.makedirs(folder, exist_ok=True)
name = one("--profile-export-file").replace(".json", "_genai_perf.json")
json.dump(report, open(os.path.join(folder, name), "w"))
if os.environ.get("RSI_STUB_SECOND_REPORT"):
    json.dump(report, open(os.path.join(folder, "another_genai_perf.json"), "w"))
print("PROFILE_ARGS " + " ".join(argv), flush=True)
'''


@pytest.fixture
def stub(tmp_path):
    """A genai-perf executable, and a directory that can pass for a tokenizer."""
    cli = tmp_path / "genai-perf-stub"
    cli.write_text(STUB)
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}")
    return cli, tokenizer


@pytest.fixture
def endpoint():
    """A real OpenAI-compatible /v1/models, so reachability is exercised."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            raw = b'{"object":"list","data":[{"id":"a-model"}]}'
            self.send_response(200 if self.path.rstrip("/").endswith("/models") else 404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    server, port = serve_on_a_port_of_its_own(Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield "http://127.0.0.1:%d/v1" % port
    finally:
        server.shutdown()


def runtime(stub=None, **extra):
    body = {"version": "0.0.16", "dependencies": dict(PINNED), "endpoint_type": "chat",
            "requests": 4, "concurrency": 1, "warmup_requests": 0,
            "data": {"prompt_tokens": 24, "output_tokens": 32},
            "tokenizer": "/nonexistent-tokenizer", "stream": False, "timeout_s": 120}
    if stub is not None:
        cli, tokenizer = stub
        body["python"] = sys.executable
        body["genai_perf"] = str(cli)
        body["tokenizer"] = str(tokenizer)
    body.update(extra)
    return body


def make_target(stub=None, *, metrics=ASKED, candidate_sha256=None, **extra):
    target = {"adapter": "genai_perf", "suite": "a-profile", "split": "all",
              "metrics": [{"id": name} for name in metrics],
              "evaluator_runtime": runtime(stub, **extra),
              "execution_context": {}}
    if candidate_sha256 is not None:
        target["execution_context"] = {"candidate_sha256": candidate_sha256}
    target["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(target)
    return target


def write_deployment(tmp_path, body):
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def static(base_url, **extra):
    return {"deployment": {"kind": "static", "model": "a-model", "base_url": base_url, **extra}}


# -- configuration refusals ---------------------------------------------------

def test_a_key_cannot_be_configured_at_all():
    for field in ("api_key", "api_key_env"):
        with pytest.raises(GenaiPerfConfigurationError, match="process list"):
            make_target(**{field: "no"})


@pytest.mark.parametrize("field,value,why", [
    ("version", "", "explicitly pinned"),
    ("endpoint_type", "embeddings", "endpoint_type must be one of"),
    ("requests", 0, "no request budget"),
    ("requests", True, "no request budget"),
    ("concurrency", 0, "concurrency must be an integer"),
    ("warmup_requests", -1, "warmup_requests must be an integer"),
    ("data", {"prompt_tokens": 24}, "prompt_tokens and output_tokens"),
    ("data", {"prompt_tokens": 24, "output_tokens": 0}, "prompt_tokens and output_tokens"),
    ("tokenizer", "gpt2", "stand-in tokenizer"),
    ("stream", "yes", "stream must be true or false"),
    ("output_token_counts", "all", "content field only"),
    ("dependencies", {"x": 1}, "explicit strings"),
    ("dependencies", {}, "records nothing"),
])
def test_a_configuration_that_cannot_be_executed_is_refused(field, value, why):
    with pytest.raises(GenaiPerfConfigurationError, match=why):
        make_target(**{field: value})


def test_an_unknown_runtime_field_is_refused():
    with pytest.raises(GenaiPerfConfigurationError, match="unknown genai_perf"):
        make_target(profile={"kind": "concurrent"})


def test_a_metric_this_bridge_does_not_report_is_refused(stub):
    with pytest.raises(EvaluationRuntimeError, match="does not report"):
        GenaiPerfProfileAdapter.from_target(make_target(stub, metrics=("goodput.avg",)))


def test_the_fingerprint_moves_with_the_measurement(stub):
    def fingerprint(**extra):
        return make_target(stub, **extra)["evaluator_runtime"]["fingerprint"]
    assert len({fingerprint(),
                fingerprint(requests=9),
                fingerprint(concurrency=4),
                fingerprint(warmup_requests=2),
                fingerprint(endpoint_type="completions"),
                fingerprint(data={"prompt_tokens": 128, "output_tokens": 32}),
                fingerprint(stream=True),
                fingerprint(output_token_counts="content_only")}) == 8, \
        "every knob that changes what was measured changes it"


def test_the_wait_for_the_deployment_is_not_part_of_what_was_measured(stub):
    """reach_timeout_s and env change how the endpoint is reached, not what the
    profile is, so neither may move the fingerprint. env carrying the proxy is
    the reason this matters: giving a run outbound access must not invalidate a
    fingerprint the task package pinned."""
    base = make_target(stub)["evaluator_runtime"]["fingerprint"]
    assert base == make_target(stub, reach_timeout_s=5)["evaluator_runtime"]["fingerprint"]
    assert base == make_target(stub, env={"HTTPS_PROXY": "http://a-proxy:1"},
                               )["evaluator_runtime"]["fingerprint"]


def test_the_fingerprint_is_checked_before_the_run(stub):
    target = make_target(stub)
    target["evaluator_runtime"]["fingerprint"] = "0" * 64
    with pytest.raises(EvaluationRuntimeError, match="fingerprint differs"):
        GenaiPerfProfileAdapter.from_target(target)


# -- the two refusals that are this bridge's own ------------------------------

@pytest.mark.parametrize("name", [f"{metric}.avg" for metric in STREAMING_ONLY])
def test_the_streaming_metrics_are_refused_without_streaming(stub, name):
    """0.0.16 reports a time_to_first_token without streaming and it is request
    latency to the last digit, so it is refused rather than renamed or noted."""
    with pytest.raises(EvaluationRuntimeError, match="request latency to the last"):
        GenaiPerfProfileAdapter.from_target(
            make_target(stub, metrics=("request_count.avg", name)))


@pytest.mark.parametrize("name", [f"{metric}.avg" for metric in STREAMING_ONLY])
def test_the_streaming_metrics_are_selectable_with_streaming(stub, name):
    target = make_target(stub, stream=True, output_token_counts="content_only",
                         metrics=("request_count.avg", name))
    assert GenaiPerfProfileAdapter.from_target(target).name == "genai_perf"


def test_a_non_streaming_ttft_would_have_been_request_latency(stub, tmp_path, endpoint):
    """The measured fact behind the refusal, reproduced: ask the stub for the
    latency in both modes and the numbers are the same object twice without
    streaming and different with it."""
    without = make_target(stub, metrics=("request_latency.avg",))
    adapter = GenaiPerfProfileAdapter.from_target(without)
    receipt = adapter.score(write_deployment(tmp_path, static(endpoint)), without,
                            run_dir=tmp_path / "plain")
    report = json.loads(next((tmp_path / "plain").glob(
        "genai-perf/**/*_genai_perf.json")).read_text())
    assert report["time_to_first_token"]["avg"] == report["request_latency"]["avg"] \
        == receipt.metrics["request_latency.avg"], "the equality the refusal exists for"

    streamed = make_target(stub, stream=True, metrics=("request_latency.avg",
                                                       "time_to_first_token.avg"))
    adapter = GenaiPerfProfileAdapter.from_target(streamed)
    receipt = adapter.score(write_deployment(tmp_path, static(endpoint)), streamed,
                            run_dir=tmp_path / "streamed")
    assert receipt.metrics["time_to_first_token.avg"] != receipt.metrics["request_latency.avg"]


@pytest.mark.parametrize("name", [f"{metric}.avg" for metric in CONTENT_ONLY])
def test_an_output_token_metric_needs_the_declaration(stub, name):
    """genai_perf counts the content field only, so a target that selects an
    output-token metric has to say it knows that."""
    with pytest.raises(EvaluationRuntimeError, match="content field only"):
        GenaiPerfProfileAdapter.from_target(
            make_target(stub, stream=True, metrics=("request_count.avg", name)))
    target = make_target(stub, stream=True, output_token_counts="content_only",
                         metrics=("request_count.avg", name))
    assert GenaiPerfProfileAdapter.from_target(target).name == "genai_perf"


def test_the_streaming_refusal_is_a_mode_error_not_an_unknown_name():
    """A streaming-only metric is a real metric id, so it has to be refused for
    the reason it is refused -- the message the next person reads decides
    whether they turn streaming on or go looking for a typo."""
    for metric in STREAMING_ONLY:
        assert f"{metric}.avg" in REPORTED
        assert f"{metric}.avg" not in allowed_metrics({"stream": False})
        assert f"{metric}.avg" in allowed_metrics({"stream": True})


# -- the candidate is the deployment under test -------------------------------

@pytest.mark.parametrize("body,why", [
    ({"items": []}, "must be {'deployment'"),
    ({"deployment": {"kind": "guidellm_mock_server", "model": "m"}}, "must be static"),
    ({"deployment": {"kind": "static", "model": "m"}}, "http base_url"),
    ({"deployment": {"kind": "static", "model": "m", "base_url": "ws://x/v1"}}, "http base_url"),
    ({"deployment": {"kind": "static", "base_url": "http://x/v1"}}, "must name the model"),
    ({"deployment": {"kind": "static", "model": "m", "base_url": "http://x/v1",
                     "ttft_ms": 1}}, "names a model and an http base_url"),
])
def test_a_deployment_that_cannot_be_measured_is_refused(tmp_path, body, why):
    with pytest.raises(GenaiPerfConfigurationError, match=why):
        read_deployment(write_deployment(tmp_path, body))


def test_a_deployment_that_is_not_the_frozen_one_is_refused(stub, tmp_path):
    target = make_target(stub, candidate_sha256="0" * 64)
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="differs from the frozen submission"):
        adapter.score(write_deployment(tmp_path, static("http://127.0.0.1:1/v1")), target,
                      run_dir=tmp_path / "run")


def test_a_tokenizer_that_is_not_here_is_refused_before_the_endpoint_is_touched(stub, tmp_path):
    target = make_target(stub, tokenizer=str(tmp_path / "not-a-tokenizer"))
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="is not a directory here"):
        adapter.score(write_deployment(tmp_path, static("http://127.0.0.1:1/v1")), target,
                      run_dir=tmp_path / "run")


# -- end to end ---------------------------------------------------------------

def test_a_named_endpoint_is_reached_and_profiled(stub, tmp_path, endpoint):
    target = make_target(stub, metrics=ASKED + ("output_sequence_length.avg",),
                         output_token_counts="content_only")
    adapter = GenaiPerfProfileAdapter.from_target(target)
    receipt = adapter.score(write_deployment(tmp_path, static(endpoint, served_by="a vllm we run")),
                            target, run_dir=tmp_path / "run")
    assert set(receipt.metrics) == set(ASKED) | {"output_sequence_length.avg"}
    assert receipt.metrics["request_count.avg"] == 4.0
    assert receipt.metrics["request_latency.avg"] == 100.0
    assert receipt.metrics["request_latency.p50"] == 100.0
    assert receipt.metrics["request_throughput.avg"] == 10.0
    # Derived from the configured workload, so a worker that handed the CLI the
    # wrong numbers would be visible here rather than plausible.
    assert receipt.metrics["input_sequence_length.avg"] == 24.0
    assert receipt.metrics["output_sequence_length.avg"] == 32.0
    body = json.loads((tmp_path / "run" / "receipt.json").read_text())
    assert body["deployment"] == {"kind": "static", "model": "a-model", "measured": endpoint,
                                  "served_by": "a vllm we run"}
    assert {key: body["profile"][key] for key in body["profile"] if key != "proxy_env"} == {
        "endpoint_type": "chat", "requests": 4, "concurrency": 1, "warmup_requests": 0,
        "prompt_tokens": 24, "output_tokens": 32, "stream": False, "tokenizer": str(stub[1])}
    assert body["dependency_versions"] == PINNED, "read back inside the run, not off the config"
    assert "genai_perf_version" not in body, (
        "a version field fed by whatever dependencies pinned would be null when it pinned "
        "nothing; dependency_versions is the record")


def test_the_receipt_records_which_proxy_variables_the_profile_ran_with(stub, tmp_path, endpoint):
    """Which proxy variables were set is a fact about the measurement, so the
    receipt carries it rather than a later sentence -- names only, never values,
    because the value is a site value. It is deliberately not a `proxied`
    boolean: the worker cannot see whether the configuration or the surrounding
    shell set them, and a Host with its own proxy would turn that boolean into a
    guess wearing a measurement's clothes."""
    target = make_target(stub, env={"HTTPS_PROXY": "http://127.0.0.1:1",
                                    "MULTIVAC_RSI_TEST_MARK": "1",
                                    "no_proxy": "127.0.0.1,localhost"})
    adapter = GenaiPerfProfileAdapter.from_target(target)
    adapter.score(write_deployment(tmp_path, static(endpoint)), target, run_dir=tmp_path / "run")
    body = json.loads((tmp_path / "run" / "receipt.json").read_text())
    assert "HTTPS_PROXY" in body["profile"]["proxy_env"]
    assert all("://" not in name and "/" not in name for name in body["profile"]["proxy_env"]), \
        "names, not values"


def test_an_unreachable_endpoint_says_what_is_usually_wrong(stub, tmp_path):
    # The port stays reserved for the whole test: a port chosen and released
    # can be bound by another suite, and then the endpoint is reachable and
    # this test is testing nothing.
    with a_port_nothing_listens_on() as port:
        target = make_target(stub, reach_timeout_s=1)
        adapter = GenaiPerfProfileAdapter.from_target(target)
        with pytest.raises(EvaluationRuntimeError, match="gives it the proxy"):
            adapter.score(write_deployment(tmp_path, static("http://127.0.0.1:%d/v1" % port)),
                          target, run_dir=tmp_path / "run")


def test_the_streaming_crash_is_reported_as_the_endpoint_shape_it_is(stub, tmp_path, endpoint):
    """The IndexError at llm_profile_data_parser.py:518 is about the endpoint's
    final chunk, not the request, and the next person needs to be told which."""
    target = make_target(stub, stream=True, metrics=("request_count.avg",),
                         env={"RSI_STUB_STREAM_INDEXERROR": "1"})
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="usage-only chunk whose choices are"):
        adapter.score(write_deployment(tmp_path, static(endpoint)), target,
                      run_dir=tmp_path / "run")


def test_a_profile_short_of_its_request_budget_is_not_the_declared_measurement(stub, tmp_path,
                                                                               endpoint):
    target = make_target(stub, env={"RSI_STUB_COUNT": "1"})
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="of the 4 requests asked for"):
        adapter.score(write_deployment(tmp_path, static(endpoint)), target,
                      run_dir=tmp_path / "run")


def test_a_metric_the_report_does_not_carry_fails_the_run(stub, tmp_path, endpoint):
    target = make_target(stub, env={"RSI_STUB_DROP": "input_sequence_length"})
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="carries no input_sequence_length"):
        adapter.score(write_deployment(tmp_path, static(endpoint)), target,
                      run_dir=tmp_path / "run")


def test_a_report_value_that_is_not_a_number_fails_the_run(stub, tmp_path, endpoint):
    target = make_target(stub, env={"RSI_STUB_NAN": "n/a"})
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="is not a number"):
        adapter.score(write_deployment(tmp_path, static(endpoint)), target,
                      run_dir=tmp_path / "run")


def test_two_reports_are_not_one_profile(stub, tmp_path, endpoint):
    target = make_target(stub, env={"RSI_STUB_SECOND_REPORT": "1"})
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="this contract drives one profile"):
        adapter.score(write_deployment(tmp_path, static(endpoint)), target,
                      run_dir=tmp_path / "run")


def test_a_dependency_version_that_moved_fails_the_run(stub, tmp_path, endpoint):
    target = make_target(stub, dependencies={"pytest": "0.0.0"})
    adapter = GenaiPerfProfileAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="dependency version differs"):
        adapter.score(write_deployment(tmp_path, static(endpoint)), target,
                      run_dir=tmp_path / "run")


def test_a_configuration_selects_it_by_name(stub):
    """It has to be reachable the way a run configuration reaches an evaluator,
    not only by importing the class."""
    adapter = evaluation_adapter_from_config(make_target(stub))
    assert adapter.name == "genai_perf"
    assert Path(adapter.command[0]) == Path(sys.executable)
    registry = default_evaluation_registry()
    assert registry.describe("evaluation_backend", "genai_perf") is not None


def test_every_reported_metric_is_a_report_path():
    for name in REPORTED:
        metric, _, statistic = name.rpartition(".")
        assert metric and statistic and "." not in metric, name


# -- the committed smoke configuration ----------------------------------------

SMOKE = Path(__file__).parents[1] / "examples/adapter_smoke/genai_perf.json"


def test_the_smoke_configuration_is_one_this_bridge_accepts():
    """The committed configuration behind the catalog row's numbers. Its
    fingerprint is in the file, so a change to the worker or to any field the
    protocol covers makes this fail here rather than at the start of a run."""
    target = json.loads(SMOKE.read_text(encoding="utf-8"))["evaluation"]["target"]
    assert target["evaluator_runtime"]["fingerprint"] == protocol_fingerprint(target)
    assert target["evaluator_runtime"]["stream"] is True, (
        "the row's TTFT is only a TTFT because this streams")
    selected = [metric["id"] for metric in target["metrics"]]
    assert set(selected) <= set(allowed_metrics(target["evaluator_runtime"]))
    assert any(name.startswith("time_to_first_token") for name in selected)


def test_the_smoke_candidate_is_a_deployment_this_bridge_can_measure(tmp_path):
    candidate = json.loads(SMOKE.read_text(encoding="utf-8"))["evaluation"]["candidate"]
    deployment = read_deployment(write_deployment(tmp_path, candidate))
    assert deployment["kind"] == "static"
    assert deployment["base_url"].startswith("http://")
