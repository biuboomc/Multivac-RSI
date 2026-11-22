import copy
import json

import pytest

from multivac_rsi_evals_posttrain.aime_inspect_receipt import validate_inspect_log


def log():
    return {"status": "success", "eval": {"task": "inspect_evals/aime2025",
        "model": "vllm//job/final_model", "model_args": {"gpu_memory_utilization": .8, "chat_template": "/opt/templates/llama3.jinja"},
        "dataset": {"name": "math-ai/aime25", "samples": 30, "sample_ids": [str(i) for i in range(30)], "shuffled": False},
        "model_generate_config": {"max_tokens": 16000, "max_connections": 6}},
        "results": {"total_samples": 30, "completed_samples": 30,
            "scores": [{"name": "aime_scorer", "scored_samples": 30, "unscored_samples": 0,
                        "metrics": {"accuracy": {"value": .4}}}]},
        "samples": [{"id": str(i), "epoch": 1, "scores": {"aime_scorer": {"value": "C" if i < 12 else "I"}}}
                    for i in range(30)]}


def test_accepts_complete_log_and_returns_only_numeric_summary():
    result = validate_inspect_log(log(), expected_model="/job/final_model", expected_template="/opt/templates/llama3.jinja",
        max_tokens=16000, max_connections=6, gpu_memory_utilization=.8)
    assert result == {"samples": 30, "correct": 12, "accuracy": .4, "sample_ids": [str(i) for i in range(30)]}


@pytest.mark.parametrize("case", ["partial", "errors", "duplicate", "wrong_dataset", "wrong_model", "wrong_template",
    "wrong_budget", "unscored", "bad_score", "metric_mismatch", "shuffled"])
def test_rejects_incomplete_or_changed_protocol(case):
    raw = log()
    if case == "partial": raw["results"]["completed_samples"] = 29
    elif case == "errors": raw["samples"][0]["error"] = {"message": "failure"}
    elif case == "duplicate": raw["samples"][1]["id"] = "0"
    elif case == "wrong_dataset": raw["eval"]["dataset"]["name"] = "other"
    elif case == "wrong_model": raw["eval"]["model"] = "vllm/other"
    elif case == "wrong_template": raw["eval"]["model_args"]["chat_template"] = "other"
    elif case == "wrong_budget": raw["eval"]["model_generate_config"]["max_tokens"] = 256
    elif case == "unscored": raw["results"]["scores"][0]["unscored_samples"] = 1
    elif case == "bad_score": raw["samples"][0]["scores"]["aime_scorer"]["value"] = "P"
    elif case == "metric_mismatch": raw["results"]["scores"][0]["metrics"]["accuracy"]["value"] = .9
    elif case == "shuffled": raw["eval"]["dataset"]["shuffled"] = True
    with pytest.raises(ValueError):
        validate_inspect_log(raw, expected_model="/job/final_model", expected_template="/opt/templates/llama3.jinja",
            max_tokens=16000, max_connections=6, gpu_memory_utilization=.8)
