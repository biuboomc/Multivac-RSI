"""The promptfoo bridge: a candidate's prompts, the task's exam.

The worker here is JavaScript, because the image promptfoo lives in is a Node
image with no interpreter at all. These tests put a stub node script where
that worker stands, the way the VLMEvalKit tests put a stub where ``run.py``
stands, so what is under test is the contract: which configurations are
refused, what a candidate may carry, and that the receipt's metrics are the
ones the target asked for.
"""
import json
import os
import shutil
import sys

import pytest

from multivac_rsi.evaluation_runtime import EvaluationRuntimeError, default_evaluation_registry
from multivac_rsi_evals_frameworks.promptfoo import (REPORTED, WORKER_SHA256, PromptfooAdapter,
                                          PromptfooConfigurationError, candidate_digest,
                                          protocol_fingerprint, read_prompts)

PROVIDERS = [{"id": "openai:chat:a-model"}]
TESTS = [{"vars": {"word": "hello"},
          "assert": [{"type": "contains", "value": "hello"}]}]


def _runtime(**extra):
    runtime = {"version": "0.125.1", "providers": PROVIDERS, "tests": TESTS,
               "api_base": "https://endpoint.example/v1", "api_key_env": "A_KEY"}
    runtime.update(extra)
    return runtime


def _target(metrics=("pass_rate",), **extra):
    runtime = _runtime(**extra)
    target = {"adapter": "promptfoo", "evaluator_runtime": runtime,
              "metrics": [{"id": name, "direction": "maximize"} for name in metrics]}
    runtime["fingerprint"] = protocol_fingerprint(target)
    return target


# -- what decides the number ----------------------------------------------

def test_the_fingerprint_covers_the_providers_and_the_tests():
    base = protocol_fingerprint(_target())
    assert base != protocol_fingerprint(_target(providers=[{"id": "openai:chat:other"}]))
    assert base != protocol_fingerprint(_target(tests=[{"vars": {"word": "x"}}]))
    assert base.startswith("promptfoo-prompts-")


def test_the_fingerprint_ignores_what_does_not_decide_it():
    base = protocol_fingerprint(_target())
    assert base == protocol_fingerprint(_target(timeout_s=99))
    assert base == protocol_fingerprint(_target(env={"TZ": "UTC"}))


def test_the_fingerprint_does_not_cover_the_endpoint_root():
    """Which model is in `providers`; api_base is only where it is reached.

    It is a {site:...} value, so hashing it would mean a committed
    configuration could never match itself bound at a site. The assumption --
    two gateways serving the same model name are the same measurement -- is
    the one every endpoint-scored bridge here already makes."""
    base = protocol_fingerprint(_target())
    assert base == protocol_fingerprint(_target(api_base="https://elsewhere.example/v1"))
    assert base == protocol_fingerprint(_target(api_key_env="ANOTHER_KEY"))


def test_the_version_is_pinned():
    with pytest.raises(PromptfooConfigurationError, match="explicitly pinned"):
        protocol_fingerprint({"evaluator_runtime": dict(_runtime(), version="")})


def test_exactly_one_source_of_test_cases():
    with pytest.raises(PromptfooConfigurationError, match="exactly one source"):
        protocol_fingerprint({"evaluator_runtime": dict(_runtime(), tests_path="/t/cases.json")})
    runtime = _runtime()
    del runtime["tests"]
    with pytest.raises(PromptfooConfigurationError, match="exactly one source"):
        protocol_fingerprint({"evaluator_runtime": runtime})


def test_a_provider_is_required():
    with pytest.raises(PromptfooConfigurationError, match="at least one provider"):
        protocol_fingerprint({"evaluator_runtime": dict(_runtime(), providers=[])})


def test_the_key_is_never_in_the_target():
    for field in ("api_key", "key"):
        with pytest.raises(PromptfooConfigurationError, match=field):
            protocol_fingerprint({"evaluator_runtime": dict(_runtime(), **{field: "sk-x"})})


def test_sharing_and_the_output_path_are_this_bridge_s():
    for field in ("sharing", "output_path"):
        with pytest.raises(PromptfooConfigurationError, match=field):
            protocol_fingerprint({"evaluator_runtime": dict(_runtime(), **{field: True})})


def test_a_misspelled_runtime_field_is_refused_rather_than_ignored():
    with pytest.raises(PromptfooConfigurationError, match="provider"):
        protocol_fingerprint({"evaluator_runtime": dict(_runtime(), provider=PROVIDERS)})


# -- the candidate is the prompts and nothing else -------------------------

def test_a_candidate_carries_prompts(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"prompts": ["say {{word}}", {"raw": "repeat {{word}}",
                                                             "label": "repeat"}]}))
    assert len(read_prompts(path)) == 2


def test_a_candidate_may_not_write_its_own_exam(tmp_path):
    for field in ("tests", "assert", "defaultTest", "providers", "redteam", "scenarios",
                  "derivedMetrics", "env", "sharing", "outputPath"):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"prompts": ["p"], field: [{"anything": 1}]}))
        with pytest.raises(EvaluationRuntimeError, match=field):
            read_prompts(path)


def test_an_unknown_candidate_field_is_refused(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"prompts": ["p"], "promptz": []}))
    with pytest.raises(EvaluationRuntimeError, match="promptz"):
        read_prompts(path)


def test_an_empty_or_blank_prompt_is_refused(tmp_path):
    path = tmp_path / "c.json"
    for body in ({"prompts": []}, {"prompts": ["  "]}, {"prompts": [{"label": "no raw"}]},
                 {"prompts": [{"raw": "p", "extra": 1}]}):
        path.write_text(json.dumps(body))
        with pytest.raises(EvaluationRuntimeError):
            read_prompts(path)


def test_a_candidate_that_is_not_an_object_is_refused(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(["say x"]))
    with pytest.raises(EvaluationRuntimeError, match="object with prompts"):
        read_prompts(path)


# -- construction ----------------------------------------------------------

def test_the_target_selects_metrics_this_bridge_reports():
    adapter = PromptfooAdapter.from_target(_target(metrics=("pass_rate", "error_count")))
    assert adapter.name == "promptfoo"
    assert adapter.command[1] == "-e"
    with pytest.raises(EvaluationRuntimeError, match="promptfoo reports"):
        PromptfooAdapter.from_target(_target(metrics=("accuracy",)))
    target = _target()
    target["metrics"] = []
    target["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(target)
    with pytest.raises(EvaluationRuntimeError, match="must select metrics"):
        PromptfooAdapter.from_target(target)


def test_a_fingerprint_that_does_not_match_the_protocol_is_refused():
    target = _target()
    target["evaluator_runtime"]["fingerprint"] = "promptfoo-prompts-" + "0" * 32
    with pytest.raises(EvaluationRuntimeError, match="fingerprint differs"):
        PromptfooAdapter.from_target(target)


def test_the_key_variables_cannot_be_set_through_env():
    for reserved in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        with pytest.raises(EvaluationRuntimeError, match=reserved):
            PromptfooAdapter.from_target(_target(env={reserved: "x"}))


def test_the_worker_is_named_by_a_digest():
    assert len(WORKER_SHA256) == 64
    assert "promptfoo" in PromptfooAdapter.from_target(_target()).command[2]


def test_every_reported_metric_is_distinct_and_nonempty():
    assert len(set(REPORTED)) == len(REPORTED) and all(REPORTED)


# -- the registry ----------------------------------------------------------

def test_the_registry_carries_it_on_both_sides():
    registry = default_evaluation_registry()
    assert "promptfoo" in registry.names("evaluation")
    assert "promptfoo" in registry.names("evaluation_backend")


# -- scoring, with a stub where the worker stands --------------------------

STUB = r"""
const fs = require('fs');
const [targetPath, candidatePath, receiptPath] = process.argv.slice(1);
const target = JSON.parse(fs.readFileSync(targetPath, 'utf-8'));
const candidate = JSON.parse(fs.readFileSync(candidatePath, 'utf-8'));
if (!Array.isArray(candidate.prompts)) throw new Error('no prompts reached the worker');
if (target.evaluator_runtime.api_key && target.evaluator_runtime.api_key.length)
  throw new Error('a key reached the worker through the target');
fs.writeFileSync(receiptPath, JSON.stringify({
  metrics: {pass_rate: 0.75, cases_scored: 4, successes: 3, failures: 1, error_count: 0,
            assertions_passed: 3, assertions_failed: 1,
            prompt_count: candidate.prompts.length, best_prompt_pass_rate: 1.0,
            total_tokens: 120, duration_s: 1.5},
  promptfoo_version: target.evaluator_runtime.version,
  eval_id: 'eval-stub',
  prompts: [{label: 'one', pass_rate: 1.0, cases: 2, errors: 0, score: 2}],
  exit_status: 1,
}) + '\n');
"""

node = pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")


@node
def test_a_real_node_worker_round_trip(tmp_path):
    """The stub speaks the protocol; what is checked is everything around it."""
    candidate = tmp_path / "prompts.json"
    candidate.write_text(json.dumps({"prompts": ["say {{word}}", "repeat {{word}}"]}))
    target = _target(metrics=("pass_rate", "best_prompt_pass_rate", "error_count"))
    adapter = PromptfooAdapter.from_target(target)
    adapter.command = (shutil.which("node"), "-e", STUB, "{target}", "{candidate}", "{receipt}")
    receipt = adapter.score(candidate, target, run_dir=tmp_path / "run")
    assert receipt.adapter == "promptfoo"
    assert receipt.metrics["pass_rate"] == 0.75
    assert receipt.metrics["prompt_count"] == 2.0
    assert adapter.receipt() is receipt


@node
def test_a_candidate_that_differs_from_the_frozen_submission_is_refused(tmp_path):
    candidate = tmp_path / "prompts.json"
    candidate.write_text(json.dumps({"prompts": ["say {{word}}"]}))
    target = _target()
    target["execution_context"] = {"candidate_sha256": "0" * 64}
    adapter = PromptfooAdapter.from_target(target)
    adapter.command = (shutil.which("node"), "-e", STUB, "{target}", "{candidate}", "{receipt}")
    with pytest.raises(EvaluationRuntimeError, match="frozen submission"):
        adapter.score(candidate, target, run_dir=tmp_path / "run")
    assert candidate_digest(candidate) != "0" * 64


@node
def test_a_candidate_writing_its_own_exam_never_reaches_the_worker(tmp_path):
    candidate = tmp_path / "prompts.json"
    candidate.write_text(json.dumps({"prompts": ["p"], "tests": TESTS}))
    target = _target()
    adapter = PromptfooAdapter.from_target(target)
    adapter.command = (shutil.which("node"), "-e", "throw new Error('the worker ran')",
                       "{target}", "{candidate}", "{receipt}")
    with pytest.raises(EvaluationRuntimeError, match="own exam"):
        adapter.score(candidate, target, run_dir=tmp_path / "run")
