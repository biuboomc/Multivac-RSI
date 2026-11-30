"""Prepare an isolated two-attempt Agent pilot from pinned framework images.

This creates task configuration, never research samples or a training plan. Run
it on the control host with the platform source on PYTHONPATH.
"""
import argparse
import json
from pathlib import Path

from multivac_rsi.artifacts import path_identity
from multivac_rsi.evaluation_execution import runtime_source_identity
from multivac_rsi.monitor import payload_digest
from multivac_rsi.site_profile import backend_site_options, load_site


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--policy-template", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--control-host", required=True)
    parser.add_argument("--site", type=Path, required=True,
                        help="site profile (multivac_rsi.site.v1) supplying the rjob deployment values")
    parser.add_argument("--runner-image", required=True)
    parser.add_argument("--driver-model", required=True)
    parser.add_argument("--driver-kind", choices=("openai_compatible", "local_serve"), default="openai_compatible")
    parser.add_argument("--driver-base-url", required=True)
    parser.add_argument("--driver-api-protocol", choices=("responses", "chat_completions"), default="responses")
    parser.add_argument("--driver-output-limit-parameter", choices=("max_output_tokens", "max_tokens", "max_completion_tokens"))
    parser.add_argument("--driver-reasoning-effort", choices=("off", "minimal", "low", "medium", "high", "xhigh"))
    parser.add_argument("--driver-reasoning-levels", type=Path)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--worker-proxy-url")
    parser.add_argument("--infer-vllm-no-multiprocessing", action="store_true")
    parser.add_argument("--inference-settings", type=Path)
    parser.add_argument("--operation-timeout-s", type=int, default=7200)
    parser.add_argument("--queue-timeout-s", type=int, default=172800)
    parser.add_argument("--train-gpu", type=int, choices=(0, 1), default=1)
    parser.add_argument("--no-infer", action="store_true")
    args = parser.parse_args()
    site_rjob = backend_site_options("rjob", load_site(args.site))
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.operation_timeout_s < 1:
        parser.error("--operation-timeout-s must be positive")
    if args.queue_timeout_s < 1:
        parser.error("--queue-timeout-s must be positive")
    output_parameter = args.driver_output_limit_parameter or (
        "max_output_tokens" if args.driver_api_protocol == "responses" else "max_tokens")
    if (args.driver_api_protocol == "responses") != (output_parameter == "max_output_tokens"):
        parser.error("output limit parameter must match the selected Driver protocol")
    if bool(args.driver_reasoning_effort) != bool(args.driver_reasoning_levels):
        parser.error("reasoning selection and supported wire levels must be supplied together")
    reasoning_levels = None
    if args.driver_reasoning_levels:
        reasoning_levels = json.loads(args.driver_reasoning_levels.read_text(encoding="utf-8"))
        from multivac_rsi.runner.engines import _dsh_compatible_provider_patch
        # Validate through the same public SDK dialect before creating a run.
        import tempfile
        with tempfile.TemporaryDirectory() as validation:
            _dsh_compatible_provider_patch(Path(validation), base_url=args.driver_base_url,
                model=args.driver_model, max_tokens=args.max_tokens, timeout_s=7200,
                output_limit_parameter=output_parameter,
                api="openai-responses" if args.driver_api_protocol == "responses" else "openai-completions",
                reasoning_effort=args.driver_reasoning_effort, reasoning_levels=reasoning_levels)
    root = args.storage_root.resolve()
    run = root / "runs" / args.run_id
    package = root / "source" / "runtime" / "minimal_agent_loop" / args.run_id
    if run.exists() or package.exists():
        raise SystemExit("run or task package already exists")
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    images = {(item["role"], item["adapter"]): item for item in receipt["images"]}
    train = images["train", "llamafactory"]
    infer = images["infer", "vllm_batch"]
    heval = images["heval", "lm_eval_harness"]
    if args.no_infer:
        receipt = {"schema_version": 1,
                   "images": [item for item in receipt["images"] if item["role"] != "infer"]}
    spec = json.loads(args.policy_template.read_text(encoding="utf-8"))
    spec.update(task_id=args.run_id, run_id=args.run_id,
                goal="Improve a tiny text model through two Agent-owned training/evaluation attempts.",
                isolation_label="strict", default_image=train["image"])
    # A run can need two training, one inference and two evaluator allocations.
    # Each has its own queue deadline; execution limits stay independent.
    agent_timeout_s = 5 * (args.queue_timeout_s + args.operation_timeout_s) + 3600
    spec["budget"].update(wall_s=agent_timeout_s + 3600, gpu_s=36000, llm_tokens=300000,
                          lease_count=8, max_concurrent_leases=3,
                          max_gpu_per_lease=1, max_concurrent_gpus=1)
    for role in ("train", "infer", "heval"):
        spec["roles"][role]["max_gpu"] = 1
        spec["roles"][role]["gpu_pool"] = site_rjob["charged_group"]
    spec["agent_requestable"] = ["train", "worker"] if args.no_infer else ["train", "infer", "worker"]
    extra = spec.setdefault("extra", {})
    policies = extra.setdefault("service_execution", {})
    for role in ("train", "infer"):
        policies.setdefault(role, {})["ready_timeout_s"] = args.queue_timeout_s
    package.mkdir(parents=True)
    run.mkdir()
    save(package / "task_spec.json", spec)
    task_dir = package / "eval_tasks"
    task_dir.mkdir()
    (task_dir / "tiny_eval.jsonl").write_text(
        '{"question":"What is 1 + 1 ?","answer":"2"}\n'
        '{"question":"What is 1 + 2 ?","answer":"3"}\n', encoding="utf-8")
    (task_dir / "tiny_arithmetic.yaml").write_text(
        "task: tiny_arithmetic\n"
        "dataset_path: json\n"
        "dataset_kwargs:\n"
        "  data_files:\n"
        "    test: /job/evaluation/assets/task/tiny_eval.jsonl\n"
        "test_split: test\n"
        "output_type: generate_until\n"
        'doc_to_text: "{{question}}"\n'
        'doc_to_target: "{{answer}}"\n'
        "generation_kwargs:\n"
        "  until: [\"<eos>\"]\n"
        "  max_gen_toks: 8\n"
        "metric_list:\n"
        "  - metric: exact_match\n"
        "    aggregation: mean\n"
        "    higher_is_better: true\n", encoding="utf-8")
    digest = payload_digest(kind="code", answers={}, path=task_dir)
    evaluation = {
        "schema_version": "multivac_rsi.evaluation_config.v1", "config_id": args.run_id,
        "benchmark": "tiny arithmetic holdout", "ownership": "agent_owned",
        "baseline": {"required": False},
        "targets": [{
            "id": "tiny-arithmetic", "adapter": "lm_eval_harness",
            "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "execution_mode": "async", "required_capabilities": ["asynchronous"],
            "modality": "llm", "suite": "tiny_arithmetic", "split": "test",
            "candidate_kind": "final_model", "feedback": "aggregate",
            "metrics": [{"id": "tiny_arithmetic.exact_match,none", "direction": "maximize", "minimum_delta": 0.0}],
            "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 2},
            "evaluator_runtime": {
                "fingerprint": heval["image"], "image": heval["image"],
                "python": heval["python"], "version": heval["packages"]["lm-eval"],
                "model": "hf", "model_args": {"dtype": "float32"}, "device": "cpu",
                "include_path": "{asset:task}", "include_path_sha256": digest,
                "batch_size": 1, "num_fewshot": 0, "seed": 23, "timeout_s": args.operation_timeout_s,
                "env": {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                "execution": {
                    "transport": "compute", "python": heval["python"],
                    "ready_timeout_s": args.queue_timeout_s,
                    "lease": {"image": heval["image"], "timeout_s": args.operation_timeout_s + 120,
                              "gpu": 0, "cpu": 4, "mem_gb": 16, "disk_gb": 20},
                    "assets": {"task": {"source": str(task_dir), "sha256": digest}},
                    "plugins": [], "runtime_source_sha256": runtime_source_identity()
                }
            }
        }]
    }
    save(package / "manifest.json", {"schema_version": "1.0.0", "package_id": args.run_id,
                                      "task_spec": "task_spec.json", "opening_brief": "opening_brief.md",
                                      "evaluation_config": evaluation})
    (package / "opening_brief.md").write_text(
        "You own this two-round model-improvement study. Read .rsi/inventory.json, "
        ".rsi/run_intent.json, and the platform train and eval skills. "
        "The starting model is a tiny random GPT-2 checkpoint. Create your own "
        "LlamaFactory dataset under data/ with dataset_info.json and training examples; "
        "never inspect or train on the private evaluation assets. Write a JSON request "
        "with data_path and changes, then call multivac-rsi train submit/wait/evaluate. "
        "After the first aggregate evaluation feedback, explain your observation, "
        "change your training data or authorized recipe, and do a second train and "
        "evaluation. "
        + ("Also use multivac-rsi infer for a public probe you create, over a completed "
           "training checkpoint. Read infer.describe for the model source ID and "
           "request schema, wait for successful predictions, and report them. "
           if not args.no_infer else "")
        + "The configured limit is exactly two evaluation attempts. Select an eligible "
        "completed attempt with multivac-rsi eval request-final, write .rsi/agent_next.json "
        "as {\"stop\": true}, and report the actual metrics and decisions. "
        "When using the shell tool, omit sandbox_permissions because the current "
        "session already has permission; redundant escalation is rejected. "
        f"Allocation may remain queued for up to {args.queue_timeout_s} seconds. "
        "Keep observing the original request; do not submit duplicates just because "
        "it is queued. For long waits, use your own bounded shell polling with "
        "train/infer wait observations (at most 120 seconds each), rather than "
        "asking the Driver for another decision after each unchanged status. "
        "Use new request IDs for distinct work. Do not claim improvement without evidence.\n",
        encoding="utf-8")
    model = {"path": str(args.model), "sha256": path_identity(args.model)["sha256"]}
    config = {
        "schema_version": "multivac_rsi.run_config.v1", "package": str(package), "run_dir": str(run),
        "compute": {"backend": "rjob", "options": {
            **site_rjob, "automount_service_account_token": False,
            "control_python": "/usr/bin/python3", "workspace_mode": 511,
            "proc_runtime_writes": True, "rsi_host_root": "{run_dir}",
            "transfer_temp_root": "{run_dir}/transfer_temp", "ready_timeout_s": args.queue_timeout_s}},
        "agent": {"transport": "compute_worker", "harness": "dsh", "python": "python3",
            "timeout_s": agent_timeout_s, "session_id": args.run_id,
            "evidence": {"native_trace": "required", "native_checkpoint": "required", "max_bytes": 67108864},
            "driver": {"kind": args.driver_kind, "base_url": args.driver_base_url,
                "model": args.driver_model, "api_key_env": "RSI_DRIVER_KEY", "timeout_s": 7200,
                "api_protocol": args.driver_api_protocol, "output_limit_parameter": output_parameter},
            "env": {"DSH_PERMISSION_MODE": "danger-full-access", "RSI_DSH_FILE_TOOLS": "shell",
                    "RSI_MAX_TOKENS": str(args.max_tokens),
                    **({"RSI_DSH_REASONING_EFFORT": args.driver_reasoning_effort} if args.driver_reasoning_effort else {}),
                    **({"RSI_DSH_REASONING_LEVELS": json.dumps(reasoning_levels)} if reasoning_levels is not None else {}),
                    "NO_PROXY": "localhost,127.0.0.1",
                    **({"HTTP_PROXY": args.worker_proxy_url,
                        "HTTPS_PROXY": args.worker_proxy_url} if args.worker_proxy_url else {})},
            "worker": {"image": args.runner_image,
                "resources": {"cpu": 2, "mem_gb": 8, "disk_gb": 20}, "workdir": "/workspace",
                "tool_gate_transport": "unix_relay", "runtime_source_root": str(args.source),
                "gate": {"listen": "tcp://0.0.0.0:0", "advertise_host": args.control_host}}},
        "task_setup": {"plugin": "workspace-evaluation", "options": {}},
        "framework_images": receipt,
        "training": {"adapter_config": {"adapter": "llamafactory", "version": "0.9.3",
            "dependencies": train["packages"], "python": train["python"],
            "lease": {"image": train["image"], "timeout_s": args.operation_timeout_s, "gpu": args.train_gpu,
                      "cpu": 8, "mem_gb": 128, "disk_gb": 40}},
            "model": model,
            "recipe": {"stage": "sft", "finetuning_type": "full", "dataset": "train",
                "template": "default", "cutoff_len": 128, "max_samples": 4,
                "max_steps": 1, "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 1, "learning_rate": 0.0001,
                "save_steps": 1, "logging_steps": 1, "dataloader_num_workers": 0,
                "report_to": "none", "plot_loss": False, "fp16": False, "bf16": False},
            "mutable_fields": ["/learning_rate", "/max_steps"], "data_roots": ["data"],
            "allow_model_evolution": True},
        "inference": {"adapter_config": {"adapter": "vllm_batch", "version": infer["packages"]["vllm"],
            "dependencies": infer["packages"],
            "python": infer["python"], "lease": {"image": infer["image"],
                "timeout_s": args.operation_timeout_s, "gpu": 1, "cpu": 8, "mem_gb": 128, "disk_gb": 40},
            "env": {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"} if args.infer_vllm_no_multiprocessing else {},
            "engine_args": {"gpu_memory_utilization": 0.3, "max_model_len": 128},
            "sampling": {"max_tokens": 8, "temperature": 0.0}},
            "models": {}, "training_outputs": True, "input_roots": ["queries"]}
    }
    if args.no_infer:
        config.pop("inference")
    elif args.inference_settings:
        settings = json.loads(args.inference_settings.read_text(encoding="utf-8"))
        if not isinstance(settings, dict) or set(settings) - {"engine_args", "sampling", "env"}:
            parser.error("inference settings only contain engine_args, sampling, and env")
        config["inference"]["adapter_config"].update(settings)
    save(run / "launch.json", config)
    print(run / "launch.json")


if __name__ == "__main__":
    main()
