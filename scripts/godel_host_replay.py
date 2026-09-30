#!/usr/bin/env python3
"""Run one Host-owned Gödel solver evaluation against public or final splits.

This is a baseline/source replay helper, not the outer Agent loop. It keeps the
API key in this Host process and gives candidate ``solve`` only ``model_call``.
For production runs the candidate should be launched through isolated_exec and
the same callback should be backed by tool_rpc; this direct Host path is used
only for the first protocol smoke and records that scope explicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import threading
import time
import urllib.error
import urllib.request
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rsiplat.godel_eval import evaluate_solver, evaluate_solver_incremental


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--solver", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--limit", type=int)
    p.add_argument("--base-url", default="http://203.0.113.10:3888/v1")
    p.add_argument("--model", default="gemini-3.8-flash")
    p.add_argument("--key-env", default="RSI_LLM_API_KEY")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--task", choices=("gpqa", "drop", "both"), default="both")
    p.add_argument("--incremental-receipt", type=Path)
    args = p.parse_args()
    key = os.environ.get(args.key_env, "").strip()
    if not key:
        p.error("Host process lacks the authorized provider key")
    if args.limit is not None and not (1 <= args.limit <= 1000):
        p.error("limit must be between 1 and 1000")
    usage = []
    call_lock = threading.Lock()
    call_index = 0
    error_log = args.output.with_suffix(".provider-errors.jsonl")

    def model_call(prompt: str) -> str:
        nonlocal call_index
        if not isinstance(prompt, str) or len(prompt) > 100_000:
            raise ValueError("invalid model prompt")
        with call_lock:
            call_index += 1
            request_index = call_index
        payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}]}
        if args.model.startswith("gpt-6"):
            payload["max_completion_tokens"] = 512
        else:
            payload["temperature"] = 0.0
            payload["max_tokens"] = 512
        req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(), headers={"Authorization": "Bearer " + key,
                                                        "Content-Type": "application/json"})
        for retry in range(4):
            try:
                with urllib.request.urlopen(req, timeout=300) as response:
                    obj = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                body = exc.read(4096).decode("utf-8", "replace")
                with error_log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"request_index": request_index, "retry": retry,
                                             "status": exc.code, "body": body[:2000]}) + "\n")
                if exc.code not in {408, 425, 429, 500, 502, 503, 504} or retry == 3:
                    raise RuntimeError(f"provider HTTP {exc.code}; see Host-only diagnostics") from exc
                time.sleep(2 ** retry)
            except (urllib.error.URLError, TimeoutError) as exc:
                with error_log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"request_index": request_index, "retry": retry,
                                             "status": "transport", "body": str(exc)[:500]}) + "\n")
                if retry == 3:
                    raise RuntimeError("provider transport failure; see Host-only diagnostics") from exc
                time.sleep(2 ** retry)
        usage.append(obj.get("usage", {}))
        return str(obj["choices"][0]["message"]["content"])

    if args.incremental_receipt:
        if args.task not in {"gpqa", "drop"}:
            p.error("--incremental-receipt requires --task gpqa or drop")
        result = evaluate_solver_incremental(args.solver,
            gpqa_data=args.data_root / "gpqa_diamond.csv",
            drop_data=args.data_root / "drop_v0_dev.jsonl.gz", model_call=model_call,
            task=args.task, receipt_path=args.incremental_receipt, split=args.split,
            limit=args.limit)
        result.update({"model": args.model, "scope": "incremental Host replay"})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result)); return
    # The evaluator exposes both task metrics; this launcher can isolate one
    # task while diagnosing provider limits without silently mixing partial
    # receipts into a baseline.
    tasks = ("gpqa", "drop") if args.task == "both" else (args.task,)
    result = evaluate_solver(args.solver,
        gpqa_data=args.data_root / "gpqa_diamond.csv",
        drop_data=args.data_root / "drop_v0_dev.jsonl.gz",
        model_call=model_call, split=args.split, limit=args.limit, workers=args.workers,
        tasks=tasks)
    result.update({"status": "passed", "model": args.model, "usage": usage,
                   "scope": "direct Host baseline/source replay; not isolated Agent loop"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "metrics": result["metrics"], "rows": result["rows"], "usage_calls": len(usage)}))


if __name__ == "__main__":
    main()
