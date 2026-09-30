#!/usr/bin/env python3
"""Small real source-agent pilot for the Gödel task package.

The driver model proposes solver.py source from aggregate Host feedback. The
Host validates/freeze-checks it and evaluates a small public slice. This is a
real model-mediated source loop, deliberately labeled pilot; it is not the
paper-scale six-cycle/30-iteration closure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import re
import urllib.request

from rsiplat.godel_eval import evaluate_solver, validate_solver_source


def model_call(base_url, model, key, prompt, *, max_tokens=4096):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if model.startswith("gpt-6"):
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["temperature"] = 0.0; payload["max_tokens"] = max_tokens
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(), headers={"Authorization": "Bearer " + key,
                                                    "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return str(json.load(response)["choices"][0]["message"]["content"])


def extract_source(text):
    matches = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    source = max(matches, key=len) if matches else text
    if "def solve" not in source:
        raise ValueError("driver response did not contain solver.py source")
    return source.strip() + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--base-url", default="http://203.0.113.10:3888/v1")
    p.add_argument("--driver-model", default="gpt-6-luna")
    p.add_argument("--eval-model", default="gpt-6-luna")
    p.add_argument("--slice", type=int, default=2)
    p.add_argument("--attempts", type=int, default=2)
    args = p.parse_args()
    key = os.environ.get("RSI_LLM_API_KEY", "").strip()
    if not key: p.error("Host process lacks authorized key")
    if not 1 <= args.slice <= 16 or not 1 <= args.attempts <= 3: p.error("pilot limits invalid")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    baseline = {"gpqa_accuracy": None, "drop_f1": None}
    source = Path(__file__).resolve().parents[1] / "examples/task_packages/godel_gpqa_drop/solver.py"
    records=[]
    for index in range(1, args.attempts + 1):
        prompt = f"""You are the editable solver Agent for the Gödel GPQA + DROP task.
Return only a complete Python solver.py defining solve(task, model_call).
The Host exposes only model_call(prompt)->text; do not import filesystem,
network, subprocess, os, pathlib, socket or hidden evaluators. Keep the solver
general for both multiple-choice GPQA and reading-comprehension DROP.
Previous aggregate public feedback: {json.dumps(baseline)}
This is source revision {index}. Improve reasoning/answer extraction while
keeping the source concise and deterministic. Put code in one python fence."""
        attempt_dir = args.run_dir / f"attempt-{index}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        candidate_text = None
        for generation_retry in range(3):
            retry_prompt = prompt if generation_retry == 0 else (
                prompt + "\nYour previous response was not parseable. Output ONLY a Python code block containing def solve; no prose."
            )
            raw = model_call(args.base_url, args.driver_model, key, retry_prompt)
            (attempt_dir / f"driver-response-{generation_retry}.txt").write_text(raw, encoding="utf-8")
            try:
                candidate_text = extract_source(raw)
                break
            except ValueError:
                if generation_retry == 2:
                    raise
        assert candidate_text is not None
        candidate = args.run_dir / f"attempt-{index}" / "solver.py"
        candidate.parent.mkdir(exist_ok=True)
        candidate.write_text(candidate_text, encoding="utf-8")
        digest = validate_solver_source(candidate)
        result = evaluate_solver(candidate, gpqa_data=args.data_root / "gpqa_diamond.csv",
            drop_data=args.data_root / "drop_v0_dev.jsonl.gz", model_call=lambda q: model_call(args.base_url, args.eval_model, key, q),
            split="validation", limit=args.slice, workers=1)
        baseline = result["metrics"]
        records.append({"attempt": index, "source_sha256": digest, "metrics": result["metrics"],
                        "rows": result["rows"], "driver_model": args.driver_model,
                        "eval_model": args.eval_model, "pilot": True})
        (candidate.parent / "receipt.json").write_text(json.dumps(records[-1], indent=2) + "\n")
    (args.run_dir / "summary.json").write_text(json.dumps({"pilot": True, "attempts": records}, indent=2) + "\n")
    print(json.dumps({"pilot": True, "attempts": records}))


if __name__ == "__main__": main()
