"""The Ragas bridge's contract, with the library stubbed.

Written as DeepEval's test file's sibling, because the bridges are siblings.
What these cover is everything that does not need a judge: the configuration
refusals, the candidate identity check, the worker's own dependency check, and
one score end to end through CommandEvaluationAdapter with a stub standing in
for Ragas and for the OpenAI client.

The stub is a set of real packages on the worker's PYTHONPATH rather than a
monkeypatch, because the worker runs in a separate interpreter -- which is the
point of the bridge. Its Faithfulness scores from the case rather than
returning a constant, so a mistake that pairs a response with the wrong
context shows up as the wrong score.

The one contract difference from DeepEval is asserted here rather than left to
the docstring: ``retrieved_contexts`` is required, not refused.
"""
import json
from importlib.metadata import version
from pathlib import Path
import sys
import textwrap

import pytest

from multivac_rsi_evals_frameworks.ragas import (METRICS, REPORTED, RagasAdapter, RagasConfigurationError,
                                      candidate_digest, protocol_fingerprint, read_cases)
from multivac_rsi.evaluation_runtime import EvaluationRuntimeError, default_evaluation_registry

#: A pin the worker can actually check: a distribution this test run has.
PINNED = {"pytest": version("pytest")}

RAGAS_INIT = ""

RAGAS_LLMS_BASE = '''
def llm_factory(model, provider="openai", client=None, adapter="auto", cache=None, **kwargs):
    if client is None:
        raise AssertionError("ragas requires a pre-initialized client")
    if not getattr(client, "api_key", ""):
        raise AssertionError("the worker must pass the key it read from the environment")
    return {"model": model, "provider": provider, "base_url": client.base_url,
            "generation": dict(kwargs)}
'''

RAGAS_COLLECTIONS = '''
class MetricResult:
    def __init__(self, value, reason=None):
        self.value, self.reason = value, reason


class Faithfulness:
    def __init__(self, llm, name="faithfulness", **kwargs):
        self.llm, self.name = llm, name

    async def ascore(self, user_input, response, retrieved_contexts):
        # Not a constant: a claim is faithful when the context supports it, so
        # pairing a response with the wrong context changes the number.
        if not retrieved_contexts:
            raise AssertionError("Faithfulness scores a response against its context")
        context = " ".join(retrieved_contexts).lower()
        words = [w.strip(".,") for w in response.lower().split() if len(w) > 4]
        supported = sum(1 for w in words if w in context)
        return MetricResult(round(supported / max(len(words), 1), 4),
                            reason="stub checked " + str(len(words)) + " claims")
'''

OPENAI_INIT = '''
class AsyncOpenAI:
    def __init__(self, base_url=None, api_key=None, **kwargs):
        self.base_url, self.api_key = base_url, api_key
'''


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """A ragas and an openai the worker's interpreter can import."""
    site = tmp_path / "stub_site"
    for relative, body in (("ragas/__init__.py", RAGAS_INIT),
                           ("ragas/llms/__init__.py", ""),
                           ("ragas/llms/base.py", RAGAS_LLMS_BASE),
                           ("ragas/metrics/__init__.py", ""),
                           ("ragas/metrics/collections/__init__.py", RAGAS_COLLECTIONS),
                           ("openai/__init__.py", OPENAI_INIT)):
        path = site / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(body), encoding="utf-8")
    monkeypatch.setenv("RSI_TEST_JUDGE_KEY", "a-test-key")
    return site


def runtime(stub_site=None, **extra):
    body = {"version": "0.4.3", "dependencies": dict(PINNED), "metric": "faithfulness",
            "threshold": 0.5, "model": "a-judge-model", "provider": "openai",
            "base_url": "https://judge.example/v1", "api_key_env": "RSI_TEST_JUDGE_KEY",
            "generation": {"max_tokens": 8192}, "timeout_s": 120}
    if stub_site is not None:
        body["python"] = sys.executable
        body["env"] = {"PYTHONPATH": str(stub_site)}
    body.update(extra)
    return body


def make_target(stub_site=None, *, metrics=("faithfulness_mean",), candidate_sha256=None, **extra):
    target = {"adapter": "ragas", "suite": "a-case-set", "split": "all",
              "metrics": [{"id": name} for name in metrics],
              "evaluator_runtime": runtime(stub_site, **extra),
              "execution_context": {}}
    if candidate_sha256 is not None:
        target["execution_context"] = {"candidate_sha256": candidate_sha256}
    target["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(target)
    return target


GROUNDED = {"id": "grounded", "user_input": "Where was Einstein born?",
            "response": "Einstein was born in Germany.",
            "retrieved_contexts": ["Albert Einstein was born in Germany in 1879."]}
INVENTED = {"id": "invented", "user_input": "Where was Einstein born?",
            "response": "Einstein was born in Paris on 2 February 1901.",
            "retrieved_contexts": ["Albert Einstein was born in Germany in 1879."]}


@pytest.fixture
def cases(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [GROUNDED, INVENTED]}), encoding="utf-8")
    return path


# ------------------------------------------- the three refusals, and which inverts

def test_api_key_in_the_target_is_refused_outright():
    with pytest.raises(RagasConfigurationError, match="never written into the target"):
        protocol_fingerprint({"suite": "s", "evaluator_runtime":
                              runtime(api_key="a-real-key")})


def test_the_threshold_is_part_of_the_protocol_fingerprint():
    # Moving it moves which answers count as passing, so it cannot move
    # without the fingerprint moving with it.
    assert (protocol_fingerprint(make_target(threshold=0.5))
            != protocol_fingerprint(make_target(threshold=0.9)))


def test_the_judge_identity_is_part_of_the_protocol_fingerprint():
    base = protocol_fingerprint(make_target())
    assert protocol_fingerprint(make_target(model="another-model")) != base
    assert protocol_fingerprint(make_target(base_url="https://elsewhere.example/v1")) != base
    assert protocol_fingerprint(make_target(provider="anthropic")) != base


def test_retrieved_contexts_are_required_rather_than_refused(tmp_path):
    """The one place this bridge's input contract differs from DeepEval's.

    DeepEval offers AnswerRelevancy and refuses the metrics that also need
    retrieval context, on the ground that they are a different input contract.
    For Faithfulness that contract IS the metric, so the context is required.
    """
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [{k: v for k, v in GROUNDED.items()
                                           if k != "retrieved_contexts"}]}), encoding="utf-8")
    with pytest.raises(RagasConfigurationError, match="retrieved_contexts"):
        read_cases(path)
    path.write_text(json.dumps({"cases": [dict(GROUNDED, retrieved_contexts=[])]}),
                    encoding="utf-8")
    with pytest.raises(RagasConfigurationError, match="at least one nonempty retrieved context"):
        read_cases(path)
    path.write_text(json.dumps({"cases": [dict(GROUNDED, retrieved_contexts=["  "])]}),
                    encoding="utf-8")
    with pytest.raises(RagasConfigurationError, match="retrieved context"):
        read_cases(path)


# -------------------------------------------------------------- configuration

def test_unknown_runtime_fields_are_named():
    with pytest.raises(RagasConfigurationError, match="unknown ragas evaluator_runtime fields: wibble"):
        protocol_fingerprint(make_target(wibble=1))


def test_the_version_must_be_pinned():
    with pytest.raises(RagasConfigurationError, match="explicitly pinned"):
        protocol_fingerprint({"suite": "s", "evaluator_runtime": runtime(version="")})


def test_the_key_environment_variable_must_be_named():
    with pytest.raises(RagasConfigurationError, match="api_key_env must name"):
        protocol_fingerprint({"suite": "s", "evaluator_runtime": runtime(api_key_env="")})


def test_only_the_metrics_this_bridge_drives_are_offered():
    assert METRICS == {"faithfulness": "Faithfulness"}
    with pytest.raises(RagasConfigurationError, match="ragas metric must be one of"):
        protocol_fingerprint(make_target(metric="context_precision"))


@pytest.mark.parametrize("bad", [{"threshold": -0.1}, {"threshold": 1.1}, {"threshold": True},
                                 {"model": ""}, {"base_url": ""}, {"provider": ""},
                                 {"dependencies": {"a": 1}}, {"generation": []}])
def test_configuration_is_bounded(bad):
    with pytest.raises(RagasConfigurationError):
        protocol_fingerprint(make_target(**bad))


def test_a_target_must_select_metrics_this_bridge_reports(stub):
    with pytest.raises(EvaluationRuntimeError, match="must select metrics"):
        RagasAdapter.from_target(make_target(stub, metrics=()))
    with pytest.raises(EvaluationRuntimeError, match="target asks for"):
        RagasAdapter.from_target(make_target(stub, metrics=("bleu",)))


def test_a_fingerprint_that_does_not_match_the_configuration_is_refused(stub):
    target = make_target(stub)
    target["evaluator_runtime"]["threshold"] = 0.9   # moved after the fingerprint was taken
    with pytest.raises(EvaluationRuntimeError, match="protocol fingerprint differs"):
        RagasAdapter.from_target(target)


# ------------------------------------------------------------------ the cases

def test_the_case_shape_is_exact(tmp_path):
    path = tmp_path / "cases.json"
    for payload in ({"cases": []}, {"cases": [dict(GROUNDED, extra=1)]},
                    {"cases": [GROUNDED, GROUNDED]}, {"rows": [GROUNDED]},
                    {"cases": [dict(GROUNDED, user_input="  ")]}):
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(RagasConfigurationError):
            read_cases(path)
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(RagasConfigurationError, match="must be a JSON document"):
        read_cases(path)


def test_a_symlinked_candidate_is_refused(tmp_path, cases):
    link = tmp_path / "link.json"
    link.symlink_to(cases)
    with pytest.raises(RagasConfigurationError, match="frozen regular file"):
        candidate_digest(link)


def test_cases_that_differ_from_the_frozen_submission_are_refused(tmp_path, stub, cases):
    target = make_target(stub, candidate_sha256="0" * 64)
    adapter = RagasAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="differ from the frozen submission"):
        adapter.score(cases, target, run_dir=tmp_path / "run")


def test_the_host_is_checked_for_the_judge_key_before_the_library_runs(
        tmp_path, stub, cases, monkeypatch):
    target = make_target(stub)
    adapter = RagasAdapter.from_target(target)
    monkeypatch.delenv("RSI_TEST_JUDGE_KEY")
    with pytest.raises(EvaluationRuntimeError, match="is not set on the Host"):
        adapter.score(cases, target, run_dir=tmp_path / "run")


# -------------------------------------------------------------- the real path

def test_one_score_end_to_end_through_the_worker(tmp_path, stub, cases):
    digest = candidate_digest(cases)
    target = make_target(stub, metrics=REPORTED, candidate_sha256=digest)
    adapter = RagasAdapter.from_target(target)
    receipt = adapter.score(cases, target, run_dir=tmp_path / "run")
    assert set(receipt.metrics) == set(REPORTED)
    assert receipt.metrics["cases_scored"] == 2.0
    assert receipt.model_fingerprint == digest
    raw = json.loads((tmp_path / "run" / "receipt.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in raw["cases"]}
    # The grounded answer's claims are in its context; the invented one's are not.
    assert rows["grounded"]["score"] > rows["invented"]["score"]
    assert rows["grounded"]["passed"] is True
    assert all(row["reason"] for row in raw["cases"])
    assert receipt.metrics["faithfulness_min"] == rows["invented"]["score"]


def test_the_worker_is_given_a_resolved_class_not_the_configurations_string(tmp_path, stub, cases):
    target = make_target(stub)
    adapter = RagasAdapter.from_target(target)
    adapter.score(cases, target, run_dir=tmp_path / "run")
    written = json.loads((tmp_path / "run" / "evaluation_target.json").read_text(encoding="utf-8"))
    assert written["evaluator_runtime"]["metric_class"] == "Faithfulness"


def test_the_judge_identity_and_generation_reach_the_library(tmp_path, stub, cases):
    target = make_target(stub)
    adapter = RagasAdapter.from_target(target)
    adapter.score(cases, target, run_dir=tmp_path / "run")
    raw = json.loads((tmp_path / "run" / "receipt.json").read_text(encoding="utf-8"))
    assert raw["judge"] == {"model": "a-judge-model", "base_url": "https://judge.example/v1",
                            "provider": "openai", "threshold": 0.5}


def test_the_workers_own_dependency_check_refuses_a_drifted_image(tmp_path, stub, cases):
    target = make_target(stub, dependencies={"pytest": "0.0.0-not-installed"})
    adapter = RagasAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="dependency version differs"):
        adapter.score(cases, target, run_dir=tmp_path / "run")


def test_the_key_never_appears_in_the_target_written_to_the_run_tree(tmp_path, stub, cases):
    target = make_target(stub)
    adapter = RagasAdapter.from_target(target)
    adapter.score(cases, target, run_dir=tmp_path / "run")
    written = (tmp_path / "run" / "evaluation_target.json").read_text(encoding="utf-8")
    assert "a-test-key" not in written
    assert "RSI_TEST_JUDGE_KEY" in written      # the name, not the value


def test_feedback_is_narrowed_by_the_policy(tmp_path, stub, cases):
    target = make_target(stub, metrics=REPORTED)
    adapter = RagasAdapter.from_target(target)
    receipt = adapter.score(cases, target, run_dir=tmp_path / "run")
    narrowed = adapter.project_feedback(receipt, policy={"metrics": ["faithfulness_mean"]})
    assert list(narrowed["metrics"]) == ["faithfulness_mean"]
    assert adapter.receipt() is receipt


# ------------------------------------------------------------ the registration

def test_the_platform_registry_offers_it_as_both_an_evaluation_and_a_backend():
    registry = default_evaluation_registry()
    assert "ragas" in registry.names("evaluation")
    assert "ragas" in registry.names("evaluation_backend")


def test_a_configuration_selects_it_by_name(stub):
    from multivac_rsi.evaluation_runtime import evaluation_adapter_from_config
    adapter = evaluation_adapter_from_config(make_target(stub))
    assert type(adapter).__name__ == "RagasAdapter"
