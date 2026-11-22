"""The GuideLLM perf bridge's contract, with the CLI stubbed.

The real numbers this bridge exists for come out of GuideLLM itself, and they
are in the catalog row with the job that produced them. These cover everything
that does not need the library: the configuration refusals, the candidate --
which here is the deployment under test rather than a model -- the worker's own
dependency check, and both deployment kinds end to end with a stub standing in
for the CLI.

The stub is an executable rather than a monkeypatch because the worker runs in
a separate interpreter, which is the point of it. For the static kind the test
starts a real HTTP server in a thread, so the worker's reachability check is
exercised rather than skipped.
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
from multivac_rsi_evals_frameworks.guidellm import (GuidellmConfigurationError, REPORTED,
                                         GuidellmPerfAdapter, protocol_fingerprint,
                                         read_deployment)

#: A pin the worker can actually check: a distribution this test run has.
PINNED = {"pytest": version("pytest")}

#: Every metric the end-to-end tests ask for, so one run covers the extraction
#: of a request count, a latency, a rate and a token count.
ASKED = ("requests_successful", "requests_errored",
         "request_latency.successful.mean", "time_to_first_token_ms.successful.mean",
         "output_tokens_per_second.successful.mean", "prompt_token_count.successful.mean")

STUB = '''#!/usr/bin/env python3
"""A guidellm whose report has the real one's shape and no benchmark in it."""
import http.server, json, os, sys, threading, time

argv = sys.argv[1:]
command, rest = argv[0], argv[1:]
options = {}
for index in range(0, len(rest) - 1):
    if rest[index].startswith("--"):
        options.setdefault(rest[index], []).append(rest[index + 1])


def fields(option):
    body = {}
    for item in options.get(option, [""])[0].split(","):
        key, _, value = item.partition("=")
        body[key] = value
    return body


if command == "mock-server":
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            raw = json.dumps({"object": "list", "data": [
                {"id": options["--model"][0], "object": "model"}]}).encode()
            self.send_response(200 if self.path.rstrip("/").endswith("/models") else 404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    print("MOCK_ARGS " + " ".join(argv), flush=True)
    http.server.HTTPServer((options["--host"][0], int(options["--port"][0])),
                           Handler).serve_forever()

assert command == "run", command
backend, profile = fields("--backend"), fields("--profile")
data, tokenizer = fields("--data"), fields("--tokenizer")
constraint, seed = fields("--constraint"), fields("--seed")
assert backend["kind"] == "openai_http", backend
assert backend["target"].startswith("http://"), backend
assert tokenizer["kind"] == "huggingface_auto" and os.path.isdir(tokenizer["model"]), tokenizer
assert constraint["kind"] == "max_requests", constraint
assert seed["kind"] == "static", seed
count = int(constraint["count"])
# Values derived from the configuration, so a worker that mixed the knobs up
# produces the wrong number rather than a plausible one.
prompt_tokens = float(data["prompt_tokens"])
output_tokens = float(data["output_tokens"])
streams = float(profile["streams"])


def spread(mean):
    return {"count": count, "mean": mean, "median": mean, "min": mean, "max": mean,
            "percentiles": {"p50": mean, "p95": mean}}


errored = int(os.environ.get("RSI_STUB_ERRORED", "0"))
nan = os.environ.get("RSI_STUB_NAN")
successful = int(os.environ.get("RSI_STUB_SUCCESSFUL", str(count)))
report = {
    "metadata": {"guidellm_version": "0.8.1"},
    "benchmarks": [{
        "requests": {"successful": [{} for _ in range(successful)],
                     "errored": [{} for _ in range(errored)],
                     # Null, exactly as the real report leaves it.
                     "incomplete": [], "total": None},
        "metrics": {
            "request_latency": {"successful": spread(nan if nan else 0.5 * streams)},
            "time_to_first_token_ms": {"successful": spread(160.0)},
            "inter_token_latency_ms": {"successful": spread(10.0)},
            "output_tokens_per_second": {"successful": spread(output_tokens * 2)},
            "prompt_tokens_per_second": {"successful": spread(prompt_tokens * 2)},
            "prompt_token_count": {"successful": spread(prompt_tokens)},
            "output_token_count": {"successful": spread(output_tokens)},
            "request_concurrency": {"successful": spread(streams)},
        },
    }],
}
json.dump(report, open(fields("--output")["path"], "w"))
print("RUN_ARGS " + " ".join(argv), flush=True)
'''


@pytest.fixture
def stub(tmp_path):
    """A guidellm executable, and a directory that can pass for a tokenizer."""
    cli = tmp_path / "guidellm-stub"
    cli.write_text(STUB)
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}")
    return cli, tokenizer


def runtime(stub=None, **extra):
    body = {"version": "0.8.1", "dependencies": dict(PINNED),
            "profile": {"kind": "concurrent", "streams": 1}, "requests": 3,
            "data": {"prompt_tokens": 24, "output_tokens": 32},
            "tokenizer": "/nonexistent-tokenizer", "seed": 42, "stream": True,
            "timeout_s": 120}
    if stub is not None:
        cli, tokenizer = stub
        body["python"] = sys.executable
        body["guidellm"] = str(cli)
        body["tokenizer"] = str(tokenizer)
    body.update(extra)
    return body


def make_target(stub=None, *, metrics=ASKED, candidate_sha256=None, **extra):
    target = {"adapter": "guidellm", "suite": "a-load-profile", "split": "all",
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


MOCK = {"deployment": {"kind": "guidellm_mock_server", "model": "a-served-model",
                       "mock_server": {"ttft_ms": 150.0, "itl_ms": 10.0, "output_tokens": 32}}}


# -- configuration refusals ---------------------------------------------------

def test_a_key_cannot_be_configured_at_all():
    for field in ("api_key", "api_key_env"):
        with pytest.raises(GuidellmConfigurationError, match="process list"):
            make_target(**{field: "no"})


@pytest.mark.parametrize("field,value,why", [
    ("version", "", "explicitly pinned"),
    ("profile", {"kind": "sweep", "streams": 1}, "profile kind must be one of"),
    ("profile", {"kind": "concurrent", "streams": 0}, "streams must be a positive"),
    ("profile", {"kind": "concurrent", "rate": 1}, "takes a kind and a stream count"),
    ("requests", 0, "no request budget"),
    ("requests", True, "no request budget"),
    ("data", {"prompt_tokens": 24}, "prompt_tokens and output_tokens"),
    ("data", {"prompt_tokens": 24, "output_tokens": 0}, "prompt_tokens and output_tokens"),
    ("tokenizer", "gpt2", "stand-in tokenizer"),
    ("seed", "42", "seed must be an integer"),
    ("stream", "yes", "stream must be true or false"),
    ("dependencies", {"x": 1}, "explicit strings"),
])
def test_a_configuration_that_cannot_be_executed_is_refused(field, value, why):
    with pytest.raises(GuidellmConfigurationError, match=why):
        make_target(**{field: value})


def test_an_unknown_runtime_field_is_refused():
    with pytest.raises(GuidellmConfigurationError, match="unknown guidellm"):
        make_target(concurrency=4)


def test_a_metric_this_bridge_does_not_report_is_refused(stub):
    with pytest.raises(EvaluationRuntimeError, match="target asks for"):
        GuidellmPerfAdapter.from_target(make_target(stub, metrics=("goodput_per_second",)))


def test_the_fingerprint_moves_with_the_load(stub):
    def fingerprint(**extra):
        return make_target(stub, **extra)["evaluator_runtime"]["fingerprint"]
    base = fingerprint()
    assert len({base,
                fingerprint(requests=9),
                fingerprint(profile={"kind": "concurrent", "streams": 4}),
                fingerprint(profile={"kind": "throughput", "streams": 1}),
                fingerprint(data={"prompt_tokens": 128, "output_tokens": 32}),
                fingerprint(stream=False),
                fingerprint(seed=7)}) == 7, "every knob that changes the load changes it"


def test_the_fingerprint_is_checked_before_the_run(stub):
    target = make_target(stub)
    target["evaluator_runtime"]["fingerprint"] = "0" * 64
    with pytest.raises(EvaluationRuntimeError, match="fingerprint differs"):
        GuidellmPerfAdapter.from_target(target)


# -- the candidate is the deployment under test -------------------------------

@pytest.mark.parametrize("body,why", [
    ({"items": []}, "must be {'deployment'"),
    ({"deployment": {"kind": "vllm", "model": "m"}}, "static or guidellm_mock_server"),
    ({"deployment": {"kind": "static", "model": "m"}}, "http base_url"),
    ({"deployment": {"kind": "static", "model": "m", "base_url": "ws://x/v1"}}, "http base_url"),
    ({"deployment": {"kind": "static", "base_url": "http://x/v1"}}, "must name the model"),
    ({"deployment": {"kind": "guidellm_mock_server", "model": "m",
                     "mock_server": {"ttft_ms": -1}}}, "takes ttft_ms"),
    ({"deployment": {"kind": "guidellm_mock_server", "model": "m",
                     "mock_server": {"temperature": 1}}}, "takes ttft_ms"),
])
def test_a_deployment_that_cannot_be_measured_is_refused(tmp_path, body, why):
    with pytest.raises(GuidellmConfigurationError, match=why):
        read_deployment(write_deployment(tmp_path, body))


def test_a_deployment_that_is_not_the_frozen_one_is_refused(stub, tmp_path):
    adapter = GuidellmPerfAdapter.from_target(make_target(stub, candidate_sha256="0" * 64))
    with pytest.raises(EvaluationRuntimeError, match="differs from the frozen submission"):
        adapter.score(write_deployment(tmp_path, MOCK), make_target(stub, candidate_sha256="0" * 64),
                      run_dir=tmp_path / "run")


def test_a_tokenizer_that_is_not_here_is_refused_before_the_lease_is_used(stub, tmp_path):
    cli, tokenizer = stub
    target = make_target(stub, tokenizer=str(tmp_path / "not-a-tokenizer"))
    adapter = GuidellmPerfAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="is not a directory here"):
        adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")


# -- end to end, both deployment kinds ----------------------------------------

def test_the_mock_server_deployment_is_started_and_measured(stub, tmp_path):
    target = make_target(stub)
    adapter = GuidellmPerfAdapter.from_target(target)
    receipt = adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")
    assert set(receipt.metrics) == set(ASKED)
    assert receipt.metrics["requests_successful"] == 3.0
    assert receipt.metrics["requests_errored"] == 0.0
    assert receipt.metrics["request_latency.successful.mean"] == 0.5
    assert receipt.metrics["time_to_first_token_ms.successful.mean"] == 160.0
    # Derived from the configured workload, so a worker that passed the wrong
    # numbers to the CLI would be visible here rather than plausible.
    assert receipt.metrics["output_tokens_per_second.successful.mean"] == 64.0
    assert receipt.metrics["prompt_token_count.successful.mean"] == 24.0
    body = json.loads((tmp_path / "run" / "receipt.json").read_text())
    assert body["deployment"]["kind"] == "guidellm_mock_server"
    assert body["deployment"]["measured"].startswith("http://127.0.0.1:")
    assert body["load"] == {"profile": "concurrent", "streams": 1, "requests": 3,
                            "prompt_tokens": 24, "output_tokens": 32, "stream": True,
                            "tokenizer": str(stub[1])}
    assert body["guidellm_version"] == "0.8.1"
    assert (tmp_path / "run" / "mock-server.log").is_file(), "the server's own output is kept"


def test_a_static_deployment_is_reached_and_measured(stub, tmp_path):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            raw = b'{"object":"list","data":[{"id":"served"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    server, port = serve_on_a_port_of_its_own(Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        target = make_target(stub)
        adapter = GuidellmPerfAdapter.from_target(target)
        deployment = {"deployment": {"kind": "static", "model": "served",
                                     "base_url": "http://127.0.0.1:%d" % port,
                                     "served_by": "a vllm we run"}}
        receipt = adapter.score(write_deployment(tmp_path, deployment), target,
                                run_dir=tmp_path / "run")
        assert receipt.metrics["requests_successful"] == 3.0
        body = json.loads((tmp_path / "run" / "receipt.json").read_text())
        assert body["deployment"]["measured"] == "http://127.0.0.1:%d" % port
        assert not (tmp_path / "run" / "mock-server.log").exists(), "nothing was started"
    finally:
        server.shutdown()


def test_an_unreachable_static_deployment_says_what_is_usually_wrong(stub, tmp_path):
    # Reserved for the whole test, not merely chosen: see the note in the
    # genai-perf twin of this one.
    with a_port_nothing_listens_on() as port:
        target = make_target(stub, reach_timeout_s=1)
        adapter = GuidellmPerfAdapter.from_target(target)
        deployment = {"deployment": {"kind": "static", "model": "served",
                                     "base_url": "http://127.0.0.1:%d" % port}}
        with pytest.raises(EvaluationRuntimeError, match="no egress"):
            adapter.score(write_deployment(tmp_path, deployment), target, run_dir=tmp_path / "run")


def test_a_run_with_no_successful_request_is_not_a_measurement(stub, tmp_path):
    target = make_target(stub, env={"RSI_STUB_SUCCESSFUL": "0"})
    adapter = GuidellmPerfAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="nothing measured"):
        adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")


def test_a_run_with_errors_in_it_is_a_different_number(stub, tmp_path):
    target = make_target(stub, env={"RSI_STUB_ERRORED": "2"})
    adapter = GuidellmPerfAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="errored requests"):
        adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")


def test_a_metric_the_report_does_not_carry_fails_the_run(stub, tmp_path):
    target = make_target(stub, metrics=("requests_successful",
                                        "time_per_output_token_ms.successful.mean"))
    adapter = GuidellmPerfAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="carries no "):
        adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")


def test_a_dependency_version_that_moved_fails_the_run(stub, tmp_path):
    target = make_target(stub, dependencies={"pytest": "0.0.0"})
    adapter = GuidellmPerfAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="dependency version differs"):
        adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")


def test_a_report_value_that_is_not_a_number_fails_the_run(stub, tmp_path):
    target = make_target(stub, env={"RSI_STUB_NAN": "n/a"})
    adapter = GuidellmPerfAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="is not a number"):
        adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")


def test_a_configuration_selects_it_by_name(stub):
    """It has to be reachable the way a run configuration reaches an evaluator,
    not only by importing the class."""
    adapter = evaluation_adapter_from_config(make_target(stub))
    assert adapter.name == "guidellm"
    assert Path(adapter.command[0]) == Path(sys.executable)
    registry = default_evaluation_registry()
    assert registry.describe("evaluation_backend", "guidellm") is not None


def test_the_wait_for_the_deployment_is_not_part_of_what_was_measured(stub):
    """reach_timeout_s changes how long we wait for the endpoint to answer, not
    the load, so it must not move the fingerprint."""
    assert (make_target(stub)["evaluator_runtime"]["fingerprint"]
            == make_target(stub, reach_timeout_s=5)["evaluator_runtime"]["fingerprint"])


def test_every_reported_metric_is_either_a_count_or_a_report_path():
    for name in REPORTED:
        assert ("." not in name and name.startswith("requests_")
                or len(name.split(".")) == 3), name


def test_a_total_the_report_leaves_null_is_not_offered(stub):
    """The report carries successful/errored/incomplete as lists and leaves
    total null, so a total would have been reported as 0.0 -- a wrong number
    wearing a measurement's clothes."""
    assert "requests_total" not in REPORTED
    with pytest.raises(EvaluationRuntimeError, match="target asks for"):
        GuidellmPerfAdapter.from_target(make_target(stub, metrics=("requests_total",)))


def test_a_request_breakdown_that_is_not_a_list_is_refused(stub, tmp_path):
    cli, _tokenizer = stub
    cli.write_text(STUB.replace('"incomplete": [], "total": None},',
                                '"incomplete": None, "total": None},'))
    target = make_target(stub, metrics=("requests_successful", "requests_incomplete"))
    adapter = GuidellmPerfAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="would invent one"):
        adapter.score(write_deployment(tmp_path, MOCK), target, run_dir=tmp_path / "run")
