"""The DeepEval bridge's contract, with the library stubbed.

The real result this bridge exists for depends on a judge endpoint, so these
cover everything that does not: the configuration refusals, the candidate
identity check, the worker's own dependency check, and one end-to-end score
through CommandEvaluationAdapter with a stub standing in for DeepEval. The
stub is a package on the worker's PYTHONPATH rather than a monkeypatch,
because the worker runs in a separate interpreter -- which is the point of it.
"""
import json
from importlib.metadata import version
from pathlib import Path
import sys
import textwrap

import pytest

from multivac_rsi.evaluation_runtime import EvaluationRuntimeError, default_evaluation_registry
from multivac_rsi_evals_frameworks.deepeval import (DeepEvalConfigurationError, METRICS, REPORTED,
                                         DeepEvalAdapter, candidate_digest,
                                         protocol_fingerprint, read_cases)

#: A pin the worker can actually check: a distribution this test run has.
PINNED = {"pytest": version("pytest")}

STUB = '''
import sys, types

metrics = types.ModuleType("deepeval.metrics")
models = types.ModuleType("deepeval.models")
test_case = types.ModuleType("deepeval.test_case")


class LLMTestCase:
    def __init__(self, input, actual_output):
        self.input, self.actual_output = input, actual_output


class OpenAIModel:
    def __init__(self, model, base_url, api_key, generation_kwargs=None):
        if not api_key:
            raise AssertionError("the worker must pass the key it read from the environment")
        self.model, self.base_url = model, base_url
        self.generation_kwargs = dict(generation_kwargs or {})


class AnswerRelevancyMetric:
    def __init__(self, threshold=0.5, model=None, async_mode=False, include_reason=True):
        self.threshold, self.model = threshold, model
        self.async_mode, self.include_reason = async_mode, include_reason
        self.score, self.reason, self.success = None, None, None

    def measure(self, case):
        # A stub, but not a constant: the score depends on the case, so an
        # alignment mistake in the worker shows up as the wrong score.
        self.score = 1.0 if "paris" in case.actual_output.lower() else 0.0
        self.success = self.score >= self.threshold
        self.reason = "stub judged " + case.input[:20]


metrics.AnswerRelevancyMetric = AnswerRelevancyMetric
models.OpenAIModel = OpenAIModel
test_case.LLMTestCase = LLMTestCase
package = types.ModuleType("deepeval")
package.metrics, package.models, package.test_case = metrics, models, test_case
sys.modules["deepeval"] = package
sys.modules["deepeval.metrics"] = metrics
sys.modules["deepeval.models"] = models
sys.modules["deepeval.test_case"] = test_case
'''

CASES = {"cases": [
    {"id": "relevant", "input": "What is the capital of France?", "actual_output": "Paris."},
    {"id": "irrelevant", "input": "What is the capital of France?",
     "actual_output": "The mitochondrion is the powerhouse of the cell."},
]}


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """A deepeval the worker's interpreter can import, and the key it needs.

    A package on ``PYTHONPATH``, not a ``usercustomize`` hook. ``usercustomize``
    is imported only while user site is enabled, and a virtualenv disables it --
    ``site.ENABLE_USER_SITE`` is False in this project's venv -- so the hook
    never ran, nothing registered ``sys.modules["deepeval"]``, and the worker
    reported the library missing. The stub body is unchanged: importing the
    package still registers its own submodules, which is what lets
    ``from deepeval.metrics import ...`` resolve without files for them.
    """
    site = tmp_path / "site"
    (site / "deepeval").mkdir(parents=True)
    (site / "deepeval" / "__init__.py").write_text(textwrap.dedent(STUB), encoding="utf-8")
    monkeypatch.setenv("RSI_TEST_JUDGE_KEY", "a-test-key")
    return site


def runtime(stub_site=None, **extra):
    body = {"version": "4.3.2", "dependencies": dict(PINNED), "metric": "answer_relevancy",
            "threshold": 0.5, "model": "a-judge-model", "base_url": "https://judge.example/v1",
            "api_key_env": "RSI_TEST_JUDGE_KEY", "generation": {"max_tokens": 8192},
            "include_reason": True, "timeout_s": 120}
    if stub_site is not None:
        body["python"] = sys.executable
        body["env"] = {"PYTHONPATH": str(stub_site), "PYTHONSTARTUP": ""}
    body.update(extra)
    return body


def make_target(stub_site=None, *, metrics=("answer_relevancy_mean",), candidate_sha256=None, **extra):
    target = {"adapter": "deepeval", "suite": "a-case-set", "split": "all",
              "metrics": [{"id": name} for name in metrics],
              "evaluator_runtime": runtime(stub_site, **extra),
              "execution_context": {}}
    if candidate_sha256 is not None:
        target["execution_context"] = {"candidate_sha256": candidate_sha256}
    target["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(target)
    return target


def write_cases(tmp_path, body=None):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(body if body is not None else CASES), encoding="utf-8")
    return path


# -- configuration refusals ---------------------------------------------------

def test_the_judge_key_cannot_be_written_into_the_target():
    with pytest.raises(DeepEvalConfigurationError, match="never written into the target"):
        make_target(api_key="sk-dont-do-this")


def test_the_key_environment_variable_is_required():
    target = {"adapter": "deepeval", "suite": "s", "metrics": [{"id": "answer_relevancy_mean"}],
              "evaluator_runtime": {k: v for k, v in runtime().items() if k != "api_key_env"},
              "execution_context": {}}
    with pytest.raises(DeepEvalConfigurationError, match="api_key_env"):
        protocol_fingerprint(target)


@pytest.mark.parametrize("field,value,why", [
    ("version", "", "explicitly pinned"),
    ("metric", "something_else", "must be one of"),
    ("threshold", 1.5, "between 0 and 1"),
    ("threshold", True, "between 0 and 1"),
    ("model", "", "judge model is required"),
    ("base_url", "", "judge base_url is required"),
    ("dependencies", {"x": 1}, "version strings"),
    ("generation", [], "must be an object"),
])
def test_a_configuration_that_cannot_be_executed_is_refused(field, value, why):
    with pytest.raises(DeepEvalConfigurationError, match=why):
        make_target(**{field: value})


def test_an_unknown_runtime_field_is_refused():
    with pytest.raises(DeepEvalConfigurationError, match="unknown deepeval"):
        make_target(zzz_not_a_field=1)


def test_the_fingerprint_moves_with_the_threshold():
    first = make_target(threshold=0.5)["evaluator_runtime"]["fingerprint"]
    second = make_target(threshold=0.9)["evaluator_runtime"]["fingerprint"]
    assert first != second


def test_the_fingerprint_moves_with_the_judge():
    first = make_target(model="judge-a")["evaluator_runtime"]["fingerprint"]
    second = make_target(model="judge-b")["evaluator_runtime"]["fingerprint"]
    third = make_target(base_url="https://elsewhere.example/v1")["evaluator_runtime"]["fingerprint"]
    assert len({first, second, third}) == 3


def test_a_target_must_select_metrics_this_bridge_reports():
    with pytest.raises(EvaluationRuntimeError, match="must select metrics"):
        DeepEvalAdapter.from_target(make_target(metrics=()))
    with pytest.raises(EvaluationRuntimeError, match="deepeval reports"):
        DeepEvalAdapter.from_target(make_target(metrics=("made_up_metric",)))


def test_a_changed_fingerprint_is_refused():
    target = make_target()
    target["evaluator_runtime"]["fingerprint"] = "deepeval@sha256:" + "0" * 64
    with pytest.raises(EvaluationRuntimeError, match="fingerprint differs"):
        DeepEvalAdapter.from_target(target)


# -- the case file ------------------------------------------------------------

@pytest.mark.parametrize("body,why", [
    ({"cases": []}, "distinct ids"),
    ({"cases": [{"id": "a", "input": "q", "actual_output": "x"}, {"id": "a", "input": "q", "actual_output": "y"}]}, "distinct ids"),
    ({"cases": [{"id": "", "input": "q", "actual_output": "x"}]}, "distinct ids"),
    ({"cases": [{"id": "a", "input": "  ", "actual_output": "x"}]}, "distinct ids"),
    ({"cases": [{"id": "a", "input": "q"}]}, "distinct ids"),
    ({"cases": [{"id": "a", "input": "q", "actual_output": "x", "extra": 1}]}, "distinct ids"),
    ({"rows": []}, "distinct ids"),
])
def test_a_case_file_the_bridge_cannot_judge_is_refused(tmp_path, body, why):
    path = write_cases(tmp_path, body)
    with pytest.raises(DeepEvalConfigurationError, match=why):
        read_cases(path)


def test_cases_must_be_a_regular_file(tmp_path):
    with pytest.raises(DeepEvalConfigurationError, match="frozen regular file"):
        candidate_digest(tmp_path / "missing.json")
    link = tmp_path / "link.json"
    link.symlink_to(write_cases(tmp_path))
    with pytest.raises(DeepEvalConfigurationError, match="frozen regular file"):
        candidate_digest(link)


def test_cases_that_differ_from_the_frozen_submission_are_refused(tmp_path, stub):
    path = write_cases(tmp_path)
    target = make_target(stub, candidate_sha256="not-the-digest-of-this-file")
    adapter = DeepEvalAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="differ from the frozen submission"):
        adapter.score(path, target, run_dir=tmp_path / "run")


def test_a_missing_judge_key_is_refused_before_the_library_runs(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_TEST_JUDGE_KEY", raising=False)
    path = write_cases(tmp_path)
    target = make_target()
    adapter = DeepEvalAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="is not set on the Host"):
        adapter.score(path, target, run_dir=tmp_path / "run")


# -- one score end to end -----------------------------------------------------

def test_it_scores_a_case_set_and_reports_every_metric(tmp_path, stub):
    path = write_cases(tmp_path)
    target = make_target(stub, metrics=REPORTED, candidate_sha256=candidate_digest(path))
    adapter = DeepEvalAdapter.from_target(target)
    receipt = adapter.score(path, target, run_dir=tmp_path / "run")
    assert receipt.adapter == "deepeval"
    assert receipt.evaluator_fingerprint == target["evaluator_runtime"]["fingerprint"]
    assert receipt.model_fingerprint == candidate_digest(path)
    assert set(receipt.metrics) == set(REPORTED)
    # The stub scores on the answer, so these numbers prove the worker paired
    # each case's input with its own answer rather than mixing the rows up.
    assert receipt.metrics["answer_relevancy_mean"] == pytest.approx(0.5)
    assert receipt.metrics["answer_relevancy_min"] == pytest.approx(0.0)
    assert receipt.metrics["answer_relevancy_pass_rate"] == pytest.approx(0.5)
    assert receipt.metrics["cases_scored"] == pytest.approx(2.0)
    body = json.loads(Path(receipt.artifact).read_text(encoding="utf-8"))
    assert [row["id"] for row in body["cases"]] == ["relevant", "irrelevant"]
    assert [row["score"] for row in body["cases"]] == [1.0, 0.0]
    assert body["judge"] == {"model": "a-judge-model", "base_url": "https://judge.example/v1",
                             "threshold": 0.5}
    assert body["dependency_versions"] == PINNED
    assert adapter.receipt() is receipt


def test_the_target_written_beside_the_run_carries_no_key(tmp_path, stub):
    path = write_cases(tmp_path)
    target = make_target(stub, metrics=REPORTED, candidate_sha256=candidate_digest(path))
    adapter = DeepEvalAdapter.from_target(target)
    adapter.score(path, target, run_dir=tmp_path / "run")
    written = (tmp_path / "run" / "evaluation_target.json").read_text(encoding="utf-8")
    assert "a-test-key" not in written
    assert "RSI_TEST_JUDGE_KEY" in written
    assert json.loads(written)["evaluator_runtime"]["metric_class"] == METRICS["answer_relevancy"]


def test_the_worker_checks_its_own_dependency_versions(tmp_path, stub):
    path = write_cases(tmp_path)
    target = make_target(stub, metrics=REPORTED, dependencies={"pytest": "0.0.1-not-installed"},
                         candidate_sha256=candidate_digest(path))
    adapter = DeepEvalAdapter.from_target(target)
    with pytest.raises(EvaluationRuntimeError, match="dependency version differs"):
        adapter.score(path, target, run_dir=tmp_path / "run")


def test_the_registry_offers_it_as_an_evaluation_and_a_backend():
    registry = default_evaluation_registry()
    assert "deepeval" in registry.names("evaluation")
    assert "deepeval" in registry.names("evaluation_backend")
