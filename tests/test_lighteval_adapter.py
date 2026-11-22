"""The lighteval bridge's contract, with the library stubbed.

The real result needs a served model, so these cover everything that does not:
the four places lighteval 0.13.0's command line or its image would otherwise be
got wrong quietly, the options it deliberately does not offer, and one score
end to end through a stub ``lighteval`` on the worker's PYTHONPATH that writes
the library's own nested, clock-named output layout.
"""
import json
from importlib.metadata import version
from pathlib import Path
import sys
import textwrap

import pytest

from multivac_rsi_evals_frameworks.lighteval import (DISTRIBUTION, LightevalAdapter, LightevalRuntimeError)
from multivac_rsi.evaluation_runtime import default_evaluation_registry

PINNED = {"pytest": version("pytest")}

#: A stub whose -m entry point accepts the argv this bridge emits and writes
#: results where lighteval writes them. It scores from the model args, so a
#: mis-rendered --model-args shows up as the wrong number.
STUB = '''
import argparse, json, sys
from pathlib import Path


def main():
    argv = sys.argv[1:]
    assert argv[:2] == ["endpoint", "litellm"], argv[:2]
    parser = argparse.ArgumentParser()
    parser.add_argument("model_args")
    parser.add_argument("tasks")
    parser.add_argument("--output-dir", dest="output_dir")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-fewshot-seeds", type=int, default=None)
    parser.add_argument("--dataset-loading-processes", type=int, default=None)
    parser.add_argument("--custom-tasks", default=None)
    parser.add_argument("--reasoning-tags", default=None)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--load-tasks-multilingual", action="store_true")
    parser.add_argument("--remove-reasoning-tags", action="store_true")
    args = parser.parse_args(argv[2:])

    pairs = dict(item.split("=", 1) for item in args.model_args.split(",") if item)
    task = args.tasks.split("|")[0]
    # Depends on the real inputs rather than being a constant.
    score = round(len(pairs["model_name"]) / 100, 4)

    out = Path(args.output_dir) / "results" / pairs["model_name"].strip("/")
    out.mkdir(parents=True, exist_ok=True)
    body = {
        "config_general": {"model_name": pairs["model_name"],
                           "total_evaluation_time_secondes": 1.5,
                           "num_fewshot_seeds": args.num_fewshot_seeds},
        "results": {task: {"extractive_match": score, "extractive_match_stderr": 0.0}},
        "versions": {task: 0},
        "config_tasks": {task: {}},
        "summary_tasks": {}, "summary_general": {},
        "seen": {"model_args": args.model_args, "tasks": args.tasks,
                 "max_samples": args.max_samples, "job_id": args.job_id,
                 "custom_tasks": args.custom_tasks,
                 "remove_reasoning_tags": args.remove_reasoning_tags},
    }
    # The clock-named file inside a model directory the library names.
    (out / "results_2026-11-04T13-00-00.000000.json").write_text(
        json.dumps(body, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


@pytest.fixture
def stub_site(tmp_path):
    site = tmp_path / "stub_site"
    package = site / "lighteval"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "__main__.py").write_text(textwrap.dedent(STUB), encoding="utf-8")
    return site


def runtime(stub=None, **extra):
    body = {"fingerprint": "lighteval@sha256:" + "a" * 64,
            "dependencies": dict(PINNED),
            "tasks": "gsm8k|0",
            "model_args": {"model_name": "openai/a-served-model",
                           "base_url": "https://endpoint.example/v1",
                           "provider": "openai"},
            "max_samples": 4, "timeout_s": 300}
    if stub is not None:
        body["python"] = sys.executable
        body["env"] = {"PYTHONPATH": str(stub)}
    else:
        body["version"] = "0.13.0"
    body.update(extra)
    return body


def make_target(stub=None, **extra):
    return {"adapter": "lighteval", "suite": "gsm8k", "split": "test",
            "metrics": [{"id": "gsm8k.extractive_match"}],
            "evaluator_runtime": runtime(stub, **extra),
            "execution_context": {}}


# ------------------------------------------- the four things it would get wrong

def test_a_four_part_task_name_is_refused_because_0_13_0_does_not_take_one():
    with pytest.raises(LightevalRuntimeError, match="not\\s+suite\\|task\\|fewshot\\|truncate"):
        LightevalAdapter.from_target(make_target(tasks="lighteval|gsm8k|0|0"))
    # task|fewshot is what 0.13.0 does take.
    assert LightevalAdapter.from_target(make_target(tasks="gsm8k|0"))


def test_save_details_is_refused_because_the_image_has_no_git():
    for value in (True, False):
        with pytest.raises(LightevalRuntimeError, match="git"):
            LightevalAdapter.from_target(make_target(save_details=value))


def test_git_python_refresh_is_quiet_by_default_and_overridable(stub_site):
    # GitPython refuses to IMPORT without a git binary and lighteval imports it
    # on the main path, so without this the run dies before asking a question.
    adapter = LightevalAdapter.from_target(make_target(stub_site))
    assert adapter.env["GIT_PYTHON_REFRESH"] == "quiet"
    override = LightevalAdapter.from_target(
        make_target(stub_site, env={"GIT_PYTHON_REFRESH": "error",
                                    "PYTHONPATH": str(stub_site)}))
    assert override.env["GIT_PYTHON_REFRESH"] == "error"


def test_the_aggregated_result_is_found_under_the_model_directory_the_library_names(
        tmp_path, stub_site):
    target = make_target(stub_site)
    adapter = LightevalAdapter.from_target(target)
    receipt = adapter.score(None, target, run_dir=tmp_path / "run")
    # Neither the model directory nor the filename could have been predicted.
    assert not list((tmp_path / "run").glob("lighteval_output_*/results.json"))
    # len("openai/a-served-model") / 100, so a mis-rendered --model-args moves it.
    assert receipt.metrics["gsm8k.extractive_match"] == pytest.approx(0.21)


# ------------------------------------------------ what it deliberately refuses

@pytest.mark.parametrize("option", ["push_to_hub", "push_to_tensorboard", "results_org",
                                    "wandb", "public_run"])
def test_the_publishing_options_are_not_offered(option):
    with pytest.raises(LightevalRuntimeError, match="publishes nothing"):
        LightevalAdapter.from_target(make_target(**{option: True}))


def test_an_api_key_in_the_target_is_refused_outright():
    with pytest.raises(LightevalRuntimeError, match="never written into the target"):
        LightevalAdapter.from_target(make_target(api_key="a-real-key"))


def test_unknown_runtime_fields_are_named():
    with pytest.raises(LightevalRuntimeError, match="unknown native lighteval runtime fields: wibble"):
        LightevalAdapter.from_target(make_target(wibble=1))


def test_the_served_model_must_be_named_so_the_receipt_can_say_who_answered():
    with pytest.raises(LightevalRuntimeError, match="model_args must name"):
        LightevalAdapter.from_target(make_target(model_args={"provider": "openai"}))
    with pytest.raises(LightevalRuntimeError, match="model_args must name base_url"):
        LightevalAdapter.from_target(make_target(model_args={"model_name": "m"}))
    with pytest.raises(LightevalRuntimeError, match="model_args must be an object"):
        LightevalAdapter.from_target(make_target(model_args={}))


def test_a_comma_in_a_model_arg_is_refused_rather_than_mis_split():
    with pytest.raises(LightevalRuntimeError, match="comma or an equals sign"):
        LightevalAdapter.from_target(make_target(
            model_args={"model_name": "a,b", "base_url": "https://e.example/v1"}))


def test_the_fingerprint_must_be_digest_pinned():
    with pytest.raises(ValueError, match="digest-pinned"):
        LightevalAdapter.from_target(make_target(fingerprint="lighteval-latest"))


@pytest.mark.parametrize("bad", [{"max_samples": 0}, {"max_samples": -1},
                                 {"num_fewshot_seeds": 0}, {"dataset_loading_processes": 0},
                                 {"tasks": ""}, {"reasoning_tags": ["a"]}])
def test_options_are_bounded(bad):
    with pytest.raises(LightevalRuntimeError):
        LightevalAdapter.from_target(make_target(**bad))


def test_conflicting_version_declarations_are_refused():
    with pytest.raises(LightevalRuntimeError, match="version declarations conflict"):
        LightevalAdapter.from_target(make_target(version="0.13.0",
                                                 dependencies={DISTRIBUTION: "0.12.0"}))


# -------------------------------------------------------------- the real path

def test_the_command_is_the_librarys_own_endpoint_litellm_subcommand():
    adapter = LightevalAdapter.from_target(make_target())
    assert adapter.command[1:5] == ("-m", "lighteval", "endpoint", "litellm")
    assert "--output-dir" in adapter.command


def test_the_options_reach_the_library_as_written(tmp_path, stub_site):
    target = make_target(stub_site, job_id="a-job", custom_tasks="/tasks/mine.py",
                         remove_reasoning_tags=True)
    adapter = LightevalAdapter.from_target(target)
    adapter.score(None, target, run_dir=tmp_path / "run")
    seen = json.loads((tmp_path / "run" / "results.json").read_text(encoding="utf-8"))["seen"]
    assert seen["tasks"] == "gsm8k|0" and seen["max_samples"] == 4
    assert seen["job_id"] == "a-job" and seen["custom_tasks"] == "/tasks/mine.py"
    assert seen["remove_reasoning_tags"] is True
    assert "model_name=openai/a-served-model" in seen["model_args"]
    assert "base_url=https://endpoint.example/v1" in seen["model_args"]


def test_the_receipt_records_which_served_model_answered(tmp_path, stub_site):
    target = make_target(stub_site)
    adapter = LightevalAdapter.from_target(target)
    receipt = adapter.score(None, target, run_dir=tmp_path / "run")
    assert receipt.metadata["served_model"]["model_name"] == "openai/a-served-model"
    assert receipt.metadata["served_model"]["base_url"] == "https://endpoint.example/v1"
    assert receipt.metadata["library"] == "lighteval"
    assert receipt.metadata["tasks_executed"] == ["gsm8k"]
    # No local artefact to hash: an endpoint evaluation has no candidate.
    assert receipt.model_fingerprint is None
    assert adapter.receipt() is receipt


def test_a_candidate_that_is_given_is_still_checked_against_the_frozen_submission(
        tmp_path, stub_site):
    frozen = tmp_path / "prompts.json"
    frozen.write_text('{"a": 1}', encoding="utf-8")
    target = make_target(stub_site)
    target["execution_context"] = {"candidate_sha256": "0" * 64}
    adapter = LightevalAdapter.from_target(target)
    with pytest.raises(LightevalRuntimeError, match="differs from frozen submission"):
        adapter.score(frozen, target, run_dir=tmp_path / "run")


def test_the_host_is_checked_for_the_endpoint_key_before_the_library_runs(
        tmp_path, stub_site, monkeypatch):
    target = make_target(stub_site, api_key_env="RSI_TEST_ENDPOINT_KEY")
    adapter = LightevalAdapter.from_target(target)
    monkeypatch.delenv("RSI_TEST_ENDPOINT_KEY", raising=False)
    with pytest.raises(LightevalRuntimeError, match="is not set on the Host"):
        adapter.score(None, target, run_dir=tmp_path / "run")


def test_an_unavailable_declared_dependency_is_refused(tmp_path, stub_site):
    target = make_target(stub_site, dependencies={"not-installed-anywhere": "1.0"})
    adapter = LightevalAdapter.from_target(target)
    with pytest.raises(LightevalRuntimeError, match="declared dependency is unavailable"):
        adapter.score(None, target, run_dir=tmp_path / "run")


def test_a_nonzero_exit_is_reported_with_the_librarys_own_output(tmp_path):
    target = make_target(command=[sys.executable, "-c",
                                  "import sys; sys.stderr.write('lighteval blew up'); "
                                  "sys.exit(4)", "{results_dir}"])
    del target["evaluator_runtime"]["version"]
    adapter = LightevalAdapter.from_target(target)
    with pytest.raises(LightevalRuntimeError, match="exited 4.*blew up"):
        adapter.score(None, target, run_dir=tmp_path / "run")


def test_feedback_is_narrowed_by_the_policy(tmp_path, stub_site):
    target = make_target(stub_site)
    adapter = LightevalAdapter.from_target(target)
    receipt = adapter.score(None, target, run_dir=tmp_path / "run")
    narrowed = adapter.project_feedback(receipt, policy={"metrics": ["gsm8k.extractive_match"]})
    assert list(narrowed["metrics"]) == ["gsm8k.extractive_match"]
    assert len(adapter.project_feedback(receipt, policy={})["metrics"]) == len(receipt.metrics)


# ------------------------------------------------------------ the registration

def test_the_platform_registry_offers_it_as_both_an_evaluation_and_a_backend():
    registry = default_evaluation_registry()
    assert "lighteval" in registry.names("evaluation")
    assert "lighteval" in registry.names("evaluation_backend")


def test_a_configuration_selects_it_by_name(stub_site):
    from multivac_rsi.evaluation_runtime import evaluation_adapter_from_config
    adapter = evaluation_adapter_from_config(make_target(stub_site))
    assert type(adapter).__name__ == "LightevalAdapter"
