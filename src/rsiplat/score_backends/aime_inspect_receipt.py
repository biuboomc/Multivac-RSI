"""Strict parsing of official Inspect logs; no grading heuristic or fallback."""
from __future__ import annotations

import math


def validate_inspect_log(raw, *, expected_model, expected_template, max_tokens,
                         max_connections, gpu_memory_utilization):
    try:
        evaluation, results, samples = raw["eval"], raw["results"], raw["samples"]
        dataset, model_args = evaluation["dataset"], evaluation["model_args"]
        config = evaluation["model_generate_config"]
        if (raw.get("status") != "success" or evaluation["task"] != "inspect_evals/aime2025"
                or evaluation["model"] != "vllm/" + expected_model
                or model_args["chat_template"] != expected_template
                or model_args["gpu_memory_utilization"] != gpu_memory_utilization
                or config["max_tokens"] != max_tokens or config["max_connections"] != max_connections):
            raise ValueError("Inspect log execution differs from configured AIME protocol")
        expected_ids = [str(index) for index in range(30)]
        if (dataset["name"] != "math-ai/aime25" or dataset["samples"] != 30
                or dataset.get("shuffled") is not False
                or [str(index) for index in dataset["sample_ids"]] != expected_ids
                or results["total_samples"] != 30 or results["completed_samples"] != 30
                or len(samples) != 30):
            raise ValueError("Inspect AIME dataset is incomplete or changed")
        ids = [str(sample["id"]) for sample in samples]
        if sorted(ids, key=int) != expected_ids or any(sample.get("error") for sample in samples):
            raise ValueError("Inspect AIME samples are duplicate, missing or failed")
        scores = results["scores"]
        if (len(scores) != 1 or scores[0]["name"] != "aime_scorer"
                or scores[0]["scored_samples"] != 30 or scores[0]["unscored_samples"] != 0):
            raise ValueError("Inspect AIME scorer did not score all30 samples")
        values = [sample["scores"]["aime_scorer"]["value"] for sample in samples]
        if any(value not in {"C", "I"} for value in values):
            raise ValueError("Inspect AIME has an unsupported score value")
        correct = values.count("C")
        reported = scores[0]["metrics"]["accuracy"]["value"]
        if (type(reported) not in {int, float} or not math.isfinite(reported)
                or not math.isclose(reported, correct / 30, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Inspect aggregate differs from actual sample scores")
        return {"samples": 30, "correct": correct, "accuracy": correct / 30, "sample_ids": expected_ids}
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Inspect AIME log is missing required evidence") from error
