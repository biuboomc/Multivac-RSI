"""The evalscope bridge's contract, with the library stubbed.

These cover what a served model is not needed for: the seven things evalscope
1.14.1's command line and its report layout would otherwise get wrong quietly,
the options the bridge deliberately does not offer, and one score end to end
through a stub ``evalscope.cli.cli`` on the worker's PYTHONPATH that writes the
library's own report and review layout.

Two of them are the defects a real smoke found.  A ``general_qa`` report holds
thirteen metrics that differ only in their ``identity.dimensions``, so anything
keyed on names collapses them; and BLEU inside an offline image fails on every
item for a missing NLTK corpus while the library still aggregates it as
``0.0``.  The report fixtures here carry the real shape of both.
"""
import json
from importlib.metadata import version
from pathlib import Path
import textwrap

import pytest

from multivac_rsi_evals_frameworks.evalscope import (DISTRIBUTION, EVAL_TYPE, KEY_VARIABLE, REPORT_SCHEMA,
                                          EvalscopeAdapter, EvalscopeRuntimeError,
                                          _metric_errors, _metric_label, _report_metrics)
from multivac_rsi.evaluation_runtime import default_evaluation_registry

PINNED = {"pytest": version("pytest")}

#: A stub reached exactly the way the bridge reaches the library: ``-m
#: evalscope.cli.cli``, which is the module with the ``__main__`` guard. It
#: scores from the inputs it was handed, so a mis-rendered option shows up as
#: the wrong number rather than as a pass.
STUB = """
import argparse, json, os, sys
from pathlib import Path


def run_cmd():
    argv = sys.argv[1:]
    assert argv[0] == "eval", argv
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--model-id", dest="model_id", default=None)
    parser.add_argument("--api-url", dest="api_url")
    parser.add_argument("--api-key", dest="api_key")
    parser.add_argument("--eval-type", dest="eval_type")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--work-dir", dest="work_dir")
    parser.add_argument("--dataset-args", dest="dataset_args", type=json.loads, default=None)
    parser.add_argument("--generation-config", dest="generation_config", default=None)
    parser.add_argument("--dataset-dir", dest="dataset_dir", default=None)
    parser.add_argument("--limit", default=None)
    parser.add_argument("--repeats", default=None)
    parser.add_argument("--seed", default=None)
    parser.add_argument("--eval-batch-size", dest="eval_batch_size", default=None)
    parser.add_argument("--no-timestamp", action="store_true")
    parser.add_argument("--ignore-errors", action="store_true")
    parser.add_argument("--analysis-report", action="store_true")
    parser.add_argument("--no-collect-perf", action="store_true")
    args = parser.parse_args(argv[1:])
    if args.eval_type != "openai_api":
        raise SystemExit("eval-type: invalid choice: " + repr(args.eval_type))
    if not args.no_timestamp:
        raise SystemExit("this stub only writes the --no-timestamp layout")
    if args.api_key:
        raise SystemExit("a truthy --api-key would make the environment path dead")

    work = Path(args.work_dir)
    dataset = args.datasets[0]
    # Depends on the real inputs rather than being a constant.
    recall = round(len(args.model) / 100, 4)
    seen = {"model": args.model, "model_id": args.model_id, "api_url": args.api_url,
            "datasets": args.datasets, "dataset_args": args.dataset_args,
            "generation_config": args.generation_config, "limit": args.limit,
            "seed": args.seed, "repeats": args.repeats,
            "eval_batch_size": args.eval_batch_size, "dataset_dir": args.dataset_dir,
            "ignore_errors": args.ignore_errors, "analysis_report": args.analysis_report,
            "no_collect_perf": args.no_collect_perf,
            # The key's presence, never its value.
            "key_len": len(os.environ.get("EVALSCOPE_API_KEY", "")),
            "key_in_argv": any("sekrit" in token for token in sys.argv)}

    def metric(name, dimensions, score):
        return {"identity": {"name": name, "aggregation": "mean", "dimensions": dimensions},
                "num": 3, "score": score, "macro_score": score,
                "categories": [{"name": ["default"], "num": 3, "score": score,
                                "subsets": [{"name": "example", "score": score, "num": 3,
                                             "is_aggregate": False}]}],
                "semantics": {"metric_name": name.upper(), "kind": "quality",
                              "direction": "higher_is_better"}}

    metrics = [metric("bleu", {"ngram": n}, 0.0) for n in (1, 2, 3, 4)]
    metrics += [metric("rouge", {"ngram": 1, "statistic": "recall"}, recall),
                metric("rouge", {"ngram": 1, "statistic": "f1"}, recall / 2),
                metric("rouge", {"statistic": "recall", "variant": "l"}, recall),
                metric("rouge", {"statistic": "f1", "variant": "l"}, recall / 2)]
    report = {"schema_version": 2, "name": args.model + "@" + dataset,
              "dataset_name": dataset, "model_name": args.model, "num": 3,
              "metrics": metrics,
              "primary_metric_identity": {"name": "rouge", "aggregation": "mean",
                                          "dimensions": {"statistic": "recall",
                                                         "variant": "l"}},
              "primary_metric_unavailable_reason": None,
              "execution_summary": {"requested": 3, "succeeded": 3, "errored": 0,
                                    "incomplete": False},
              "seen": seen}
    out = work / "reports" / args.model
    out.mkdir(parents=True, exist_ok=True)
    (out / (dataset + ".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # BLEU fails per item for a missing NLTK corpus and is aggregated as 0.0.
    reviews = work / "reviews" / args.model
    reviews.mkdir(parents=True, exist_ok=True)
    with open(reviews / (dataset + "_example.jsonl"), "w", encoding="utf-8") as handle:
        for index in range(3):
            handle.write(json.dumps({
                "index": index,
                "sample_score": {"score": {
                    "value": {"bleu-1": 0.0, "Rouge-L-R": recall},
                    "status": "success",
                    "metadata": {"metric_errors": {
                        "BLEU": "LookupError: Resource 'punkt_tab' not found."}}}}}) + "\\n")


if __name__ == "__main__":
    run_cmd()
"""


@pytest.fixture
def stub_site(tmp_path):
    site = tmp_path / "stub_site"
    cli = site / "evalscope" / "cli"
    cli.mkdir(parents=True)
    (site / "evalscope" / "__init__.py").write_text("", encoding="utf-8")
    (cli / "__init__.py").write_text("", encoding="utf-8")
    (cli / "cli.py").write_text(textwrap.dedent(STUB), encoding="utf-8")
    return site


def runtime(**extra):
    body = {"fingerprint": "evalscope@sha256:" + "a" * 64,
            "dependencies": dict(PINNED),
            "model": "a-served-model",
            "api_url": "https://endpoint.example/v1/chat/completions",
            "api_key_env": "MULTIVAC_RSI_TEST_EVALSCOPE_KEY",
            "datasets": ["general_qa"],
            "timeout_s": 300}
    body.update(extra)
    return {"evaluator_runtime": body}


def adapter(**extra):
    return EvalscopeAdapter.from_target(runtime(**extra))


# ------------------------------------------------------- the command line
def test_the_module_run_is_the_cli_module_not_the_package():
    """python refuses "-m evalscope": the distribution ships no __main__.py."""
    argv = list(adapter().command)
    assert argv[1:3] == ["-m", "evalscope.cli.cli"]
    assert "evalscope" not in argv[2:3]


def test_the_eval_type_is_openai_api_and_not_the_one_the_lock_records():
    """1.14.1's EvalType has no "server"; the library lock says it does."""
    argv = list(adapter().command)
    assert EVAL_TYPE == "openai_api"
    assert argv[argv.index("--eval-type") + 1] == "openai_api"
    assert "server" not in argv


def test_the_api_key_option_is_passed_and_empty():
    """A truthy api_key wins the library's `or` and kills the env path."""
    argv = list(adapter().command)
    assert argv[argv.index("--api-key") + 1] == ""


def test_no_timestamp_is_always_passed():
    assert "--no-timestamp" in adapter().command


def test_the_work_dir_is_the_only_template_token(tmp_path):
    argv = list(adapter().command)
    assert argv[argv.index("--work-dir") + 1] == "{results_dir}"
    assert sum(token == "{results_dir}" for token in argv) == 1


def test_every_requested_benchmark_reaches_the_datasets_option():
    built = adapter(datasets=["general_qa", "gsm8k"])
    argv = list(built.command)
    index = argv.index("--datasets")
    assert argv[index + 1:index + 3] == ["general_qa", "gsm8k"]
    assert built.benchmarks == ("general_qa", "gsm8k")


def test_model_id_is_omitted_unless_configured():
    assert "--model-id" not in adapter().command
    argv = list(adapter(model_id="served/a-served-model").command)
    assert argv[argv.index("--model-id") + 1] == "served/a-served-model"


def test_dataset_args_is_json_and_not_comma_pairs():
    argv = list(adapter(dataset_args={"general_qa": {"subset_list": ["example"]}}).command)
    rendered = argv[argv.index("--dataset-args") + 1]
    assert json.loads(rendered) == {"general_qa": {"subset_list": ["example"]}}


def test_generation_config_is_comma_pairs_and_not_json():
    argv = list(adapter(generation_config={"max_tokens": 2048, "temperature": 0}).command)
    rendered = argv[argv.index("--generation-config") + 1]
    assert rendered == "max_tokens=2048,temperature=0"


def test_the_scalar_options_render_as_their_own_flags():
    argv = list(adapter(limit=3, repeats=2, seed=42, eval_batch_size=4,
                        dataset_dir="/data/sets").command)
    for flag, value in (("--limit", "3"), ("--repeats", "2"), ("--seed", "42"),
                        ("--eval-batch-size", "4"), ("--dataset-dir", "/data/sets")):
        assert argv[argv.index(flag) + 1] == value


def test_the_boolean_flags_take_no_value():
    argv = list(adapter(ignore_errors=True, analysis_report=True).command)
    assert "--ignore-errors" in argv and "--analysis-report" in argv
    assert argv[argv.index("--ignore-errors") + 1] == "--analysis-report"


def test_collect_perf_false_is_the_negative_flag():
    assert "--no-collect-perf" in adapter(collect_perf=False).command
    assert "--no-collect-perf" not in adapter(collect_perf=True).command


# ------------------------------------------------------------- refusals
@pytest.mark.parametrize("name", ["use_cache", "rerun_review", "sandbox", "use_sandbox",
                                  "sandbox_type", "agent_config", "judge", "eval_backend",
                                  "eval_config"])
def test_the_options_this_bridge_does_not_offer_are_refused(name):
    with pytest.raises(EvalscopeRuntimeError, match="not offered"):
        adapter(**{name: True})


def test_an_api_key_in_the_target_is_refused_outright():
    """The target is written to the run directory, so a key in it is a key on disk."""
    with pytest.raises(EvalscopeRuntimeError, match="api_key_env"):
        adapter(api_key="sekrit")


def test_the_key_variable_cannot_be_set_through_env():
    with pytest.raises(EvalscopeRuntimeError, match=KEY_VARIABLE):
        adapter(env={KEY_VARIABLE: "sekrit"})


def test_an_unknown_runtime_field_is_refused():
    with pytest.raises(EvalscopeRuntimeError, match="unknown native evalscope runtime fields"):
        adapter(eval_tpye="openai_api")


@pytest.mark.parametrize("name", ["model", "api_url", "api_key_env"])
def test_the_endpoint_identity_is_required(name):
    body = runtime()["evaluator_runtime"]
    body.pop(name)
    with pytest.raises(EvalscopeRuntimeError, match=name):
        EvalscopeAdapter.from_target({"evaluator_runtime": body})


def test_datasets_must_name_at_least_one_benchmark():
    with pytest.raises(EvalscopeRuntimeError, match="nonempty list"):
        adapter(datasets=[])


def test_the_evaluator_fingerprint_has_to_be_digest_pinned():
    with pytest.raises(EvalscopeRuntimeError, match="fingerprint or image is required"):
        adapter(fingerprint="")
    with pytest.raises(ValueError, match="digest-pinned"):
        EvalscopeAdapter(evaluator_fingerprint="evalscope:1.14.1", command=("python",))


# ------------------------------------------------------- the metric labels
def _metric(name, dimensions, score, display=None):
    return {"identity": {"name": name, "aggregation": "mean", "dimensions": dimensions},
            "score": score, "num": 3,
            "categories": [{"name": ["default"],
                            "subsets": [{"name": "example", "score": score, "num": 3}]}],
            "semantics": {"metric_name": display or name.upper()}}


def _report(metrics, **extra):
    body = {"schema_version": REPORT_SCHEMA, "dataset_name": "general_qa",
            "metrics": metrics,
            "primary_metric_identity": {"name": "rouge", "aggregation": "mean",
                                        "dimensions": {"statistic": "recall", "variant": "l"}},
            "primary_metric_unavailable_reason": None,
            "execution_summary": {"requested": 3, "succeeded": 3, "errored": 0,
                                  "incomplete": False}}
    body.update(extra)
    return body


def test_thirteen_metrics_that_differ_only_in_dimensions_do_not_collapse():
    """The defect a real smoke found: one key, written thirteen times, last wins."""
    metrics = [_metric("bleu", {"ngram": n}, 0.0) for n in (1, 2, 3, 4)]
    metrics += [_metric("rouge", {"ngram": n, "statistic": s}, 0.1 * n)
                for n in (1, 2) for s in ("recall", "precision", "f1")]
    metrics += [_metric("rouge", {"statistic": s, "variant": "l"}, 0.5)
                for s in ("recall", "precision", "f1")]
    assert len(metrics) == 13
    found, _ = _report_metrics(_report(metrics), prefix="general_qa", failed={})
    # One dataset-level and one subset-level key for each of the thirteen.
    assert len(found) == 26
    assert len({key.split(".")[-1] for key in found}) == 13


def test_a_metric_label_does_not_depend_on_the_reports_key_order():
    one = _metric_label({"name": "rouge", "aggregation": "mean",
                         "dimensions": {"statistic": "recall", "variant": "l"}})
    two = _metric_label({"dimensions": {"variant": "l", "statistic": "recall"},
                         "aggregation": "mean", "name": "rouge"})
    assert one == two == "rouge/mean/statistic=recall,variant=l"


def test_a_metric_identity_without_a_name_is_refused():
    with pytest.raises(EvalscopeRuntimeError, match="carries no name"):
        _metric_label({"aggregation": "mean", "dimensions": {"variant": "l"}})


def test_the_primary_metric_is_the_one_the_report_names():
    metrics = [_metric("rouge", {"statistic": "recall", "variant": "l"}, 0.6667),
               _metric("rouge", {"statistic": "f1", "variant": "l"}, 0.4667)]
    found, primary = _report_metrics(_report(metrics), prefix="general_qa", failed={})
    assert primary == "general_qa.rouge/mean/statistic=recall,variant=l"
    assert found[primary] == 0.6667


# --------------------------------------------- metrics the library failed at
def _reviews(tmp_path, errors):
    reviews = tmp_path / "reviews" / "a-served-model"
    reviews.mkdir(parents=True)
    with open(reviews / "general_qa_example.jsonl", "w", encoding="utf-8") as handle:
        for _ in range(3):
            handle.write(json.dumps(
                {"sample_score": {"score": {"metadata": {"metric_errors": errors}}}}) + "\n")
    return tmp_path


def test_a_metric_that_errored_on_every_item_is_counted_not_averaged(tmp_path):
    _reviews(tmp_path, {"BLEU": "LookupError: Resource 'punkt_tab' not found."})
    failed = _metric_errors(tmp_path)
    assert failed["BLEU"]["items"] == 3
    assert "punkt_tab" in failed["BLEU"]["error"]


def test_an_errored_metric_is_left_out_rather_than_reported_as_its_zero():
    """0.0 from a model that scored zero and 0.0 from a metric that never ran."""
    metrics = [_metric("bleu", {"ngram": 1}, 0.0),
               _metric("rouge", {"statistic": "recall", "variant": "l"}, 0.6667)]
    failed = {"BLEU": {"items": 3, "error": "LookupError"}}
    found, primary = _report_metrics(_report(metrics), prefix="general_qa", failed=failed)
    assert not [key for key in found if "bleu" in key]
    assert found[primary] == 0.6667


def test_the_primary_metric_erroring_is_refused_because_then_there_is_no_score():
    metrics = [_metric("rouge", {"statistic": "recall", "variant": "l"}, 0.0, display="ROUGE")]
    failed = {"ROUGE": {"items": 3, "error": "LookupError"}}
    with pytest.raises(EvalscopeRuntimeError, match="primary metric ROUGE errored"):
        _report_metrics(_report(metrics), prefix="general_qa", failed=failed)


def test_no_reviews_directory_means_no_failed_metrics(tmp_path):
    assert _metric_errors(tmp_path) == {}


# ------------------------------------------------------- the report schema
def test_a_report_schema_this_bridge_has_not_read_is_refused():
    with pytest.raises(EvalscopeRuntimeError, match="schema"):
        _report_metrics(_report([_metric("rouge", {"variant": "l"}, 0.5)], schema_version=3),
                        prefix="general_qa", failed={})


def test_an_incomplete_evaluation_is_not_a_score():
    body = _report([_metric("rouge", {"variant": "l"}, 0.5)])
    body["execution_summary"]["incomplete"] = True
    with pytest.raises(EvalscopeRuntimeError, match="incomplete"):
        _report_metrics(body, prefix="general_qa", failed={})


def test_items_the_library_errored_on_are_not_a_score():
    body = _report([_metric("rouge", {"variant": "l"}, 0.5)])
    body["execution_summary"].update({"errored": 2, "succeeded": 1})
    with pytest.raises(EvalscopeRuntimeError, match="errored on 2 of 3"):
        _report_metrics(body, prefix="general_qa", failed={})


def test_the_library_saying_its_primary_metric_is_unavailable_is_refused():
    body = _report([_metric("rouge", {"variant": "l"}, 0.5)],
                   primary_metric_unavailable_reason="no samples were scored")
    with pytest.raises(EvalscopeRuntimeError, match="could not compute its primary metric"):
        _report_metrics(body, prefix="general_qa", failed={})


def test_a_report_with_no_metrics_is_refused():
    with pytest.raises(EvalscopeRuntimeError, match="no metrics"):
        _report_metrics(_report([]), prefix="general_qa", failed={})


# --------------------------------------------------------------- end to end
def test_one_score_through_the_stub_library(tmp_path, stub_site, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_EVALSCOPE_KEY", "sekrit-not-a-real-key")
    built = EvalscopeAdapter.from_target(runtime(
        dependencies={}, limit=3, seed=42,
        generation_config={"max_tokens": 2048},
        dataset_args={"general_qa": {"subset_list": ["example"]}},
        env={"PYTHONPATH": str(stub_site)}))
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, runtime(), run_dir=run)

    # 0.14 is len("a-served-model") / 100: the stub scored from its real input.
    primary = receipt.metadata["primary_metrics"]["general_qa"]
    assert primary == "general_qa.rouge/mean/statistic=recall,variant=l"
    assert receipt.metrics[primary] == 0.14
    # Eight metrics, each at the dataset and the subset level, less the four
    # BLEU rows the stub failed and the bridge therefore did not report.
    assert len({key.split(".")[-1] for key in receipt.metrics}) == 4
    assert not [key for key in receipt.metrics if "bleu" in key]
    assert receipt.metadata["metric_errors"]["BLEU"]["items"] == 3
    assert Path(receipt.artifact).is_file()
    assert receipt.metadata["served_model"]["model"] == "a-served-model"


def test_the_key_reaches_the_child_environment_and_never_the_command_line(
        tmp_path, stub_site, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_EVALSCOPE_KEY", "sekrit-not-a-real-key")
    built = EvalscopeAdapter.from_target(runtime(
        dependencies={}, env={"PYTHONPATH": str(stub_site)}))
    run = tmp_path / "run"
    run.mkdir()
    built.score(None, runtime(), run_dir=run)
    report = json.loads(next(run.rglob("reports/**/general_qa.json")).read_text(encoding="utf-8"))
    assert report["seen"]["key_len"] == len("sekrit-not-a-real-key")
    assert report["seen"]["key_in_argv"] is False
    assert "sekrit-not-a-real-key" not in (run / "evaluation_target.json").read_text("utf-8")


def test_a_missing_key_on_the_host_is_refused_before_the_library_runs(tmp_path, monkeypatch):
    monkeypatch.delenv("MULTIVAC_RSI_TEST_EVALSCOPE_KEY", raising=False)
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(EvalscopeRuntimeError, match="is not set on the Host"):
        adapter(dependencies={}).score(None, runtime(), run_dir=run)


def test_feedback_is_filtered_by_the_policy(tmp_path, stub_site, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_EVALSCOPE_KEY", "sekrit-not-a-real-key")
    built = EvalscopeAdapter.from_target(runtime(
        dependencies={}, env={"PYTHONPATH": str(stub_site)}))
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, runtime(), run_dir=run)
    primary = receipt.metadata["primary_metrics"]["general_qa"]
    feedback = built.project_feedback(receipt, policy={"metrics": [primary]})
    assert feedback == {"metrics": {primary: 0.14}}
    assert built.receipt() is receipt


def test_the_registry_offers_evalscope_as_both_kinds():
    names = set(default_evaluation_registry().names())
    assert {"evaluation:evalscope", "evaluation_backend:evalscope"} <= names


def test_the_distribution_name_is_the_one_pip_knows():
    assert DISTRIBUTION == "evalscope"
