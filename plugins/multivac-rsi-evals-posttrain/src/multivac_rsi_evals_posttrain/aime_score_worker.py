"""Protected worker entry: unchanged official evaluator and strict log receipt."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


def validate_runtime_identity(protocol):
    versions = {name: importlib.metadata.version(name) for name in protocol["dependency_versions"]}
    if versions != protocol["dependency_versions"]:
        raise ValueError("AIME installed dependencies differ from frozen protocol")
    module = importlib.import_module("inspect_evals.aime2025.aime2025")
    source_sha = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    if source_sha != protocol["inspect_task_source_sha256"]:
        raise ValueError("AIME installed task source differs from frozen protocol")
    return {"dependency_versions": versions, "inspect_task_source_sha256": source_sha}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from multivac_rsi_evals_posttrain.aime_model_identity import file_manifest, require_configured_model
    from multivac_rsi_evals_posttrain.aime_inspect_receipt import validate_inspect_log
    protocol = json.loads(args.protocol.read_text())
    runtime_identity = validate_runtime_identity(protocol)
    manifest = require_configured_model(args.model, protocol["model_architecture"])
    if manifest != protocol["model_manifest"]:
        raise ValueError("worker model differs from frozen full-model manifest")
    programs = Path(__file__).parent / "aime_runtime"
    evaluator = programs / "evaluate.py"
    template = programs / "templates/llama3.jinja"
    if (hashlib.sha256(evaluator.read_bytes()).hexdigest() != protocol["evaluate_sha256"]
            or hashlib.sha256(template.read_bytes()).hexdigest() != protocol["template_sha256"]):
        raise ValueError("worker official evaluator/template differ from frozen source")
    cache = Path("/job/runtime-cache/inspect_ai")
    if file_manifest(cache) != protocol["cache_manifest"]:
        raise ValueError("worker offline dataset cache differs from frozen assets")
    args.output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-I", str(evaluator), "--model-path", str(args.model),
        "--limit", "30", "--max-tokens", str(protocol["max_tokens"]),
        "--max-connections", str(protocol["max_connections"]),
        "--gpu-memory-utilization", str(protocol["gpu_memory_utilization"]),
        "--templates-dir", str(template.parent), "--json-output-file", str(args.output / "metrics.json")]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "XDG_CACHE_HOME": "/job/runtime-cache", "INSPECT_LOG_DIR": str(args.output / "inspect-logs"),
        "HF_HOME": "/job/hf-cache", "TOKENIZERS_PARALLELISM": "false",
        "VLLM_CACHE_ROOT": "/job/vllm-cache", "TRITON_CACHE_DIR": "/job/triton-cache"}
    if protocol.get("triton_cache_manager", "native") == "same_directory":
        runtime_src = str(Path(__file__).parents[1])
        env["PYTHONPATH"] = runtime_src
        env["TRITON_CACHE_MANAGER"] = "multivac_rsi.runtime_compat.triton_cache:SameDirectoryFileCacheManager"
        # -I ignores PYTHONPATH in this child. Load the unchanged official
        # script with the trusted compatibility module path explicitly added.
        loader = "import runpy,sys; sys.path.insert(0," + repr(runtime_src) + "); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        command = [sys.executable, "-I", "-c", loader, *command[2:]]
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True,
            timeout=protocol["execution_timeout_s"], check=False)
    except subprocess.TimeoutExpired as error:
        for name, value in (("stdout", error.stdout), ("stderr", error.stderr)):
            (args.output / (name + ".log")).write_bytes(value.encode() if isinstance(value, str) else value or b"")
        raise RuntimeError("official AIME execution exceeded configured limit; retained raw diagnostics") from error
    (args.output / "stdout.log").write_text(result.stdout)
    (args.output / "stderr.log").write_text(result.stderr)
    if result.returncode != 0:
        raise RuntimeError("official AIME evaluator failed; retained raw diagnostics")
    logs = list((args.output / "inspect-logs").glob("*.json"))
    if len(logs) != 1:
        raise ValueError("official AIME evaluator must retain one completed Inspect log")
    raw = json.loads(logs[0].read_text())
    summary = validate_inspect_log(raw, expected_model=str(args.model), expected_template=str(template),
        max_tokens=protocol["max_tokens"], max_connections=protocol["max_connections"],
        gpu_memory_utilization=protocol["gpu_memory_utilization"])
    metrics = json.loads((args.output / "metrics.json").read_text())
    if metrics.get("accuracy") != summary["accuracy"]:
        raise ValueError("official metric output differs from complete Inspect samples")
    if require_configured_model(args.model, protocol["model_architecture"]) != manifest:
        raise ValueError("worker scored model changed during evaluation")
    receipt = {"status": "passed", **summary, **runtime_identity, "model_manifest": manifest,
        "evaluator_fingerprint": protocol["evaluator_fingerprint"],
        "inspect_log_sha256": hashlib.sha256(logs[0].read_bytes()).hexdigest()}
    (args.output / "worker_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": "passed", "samples": 30, "accuracy": summary["accuracy"]}), flush=True)


if __name__ == "__main__":
    main()
