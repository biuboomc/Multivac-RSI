"""Drive VLMEvalKit Gate 2 (HEVAL compute smoke) and Gate 3 (2-attempt RSI loop).

Runs real VLMEvalKit/run.py inside an isolated HEVAL lease (rjob
0-GPU CPU pod or LocalProcessBackend for offline dry-run) via the platform's
Host -> VlmevalkitTaskGroup(execution="compute") -> EvalBroker.submit_attempt
path.

A host-side OpenAI-compatible HTTP server serves:
- Two VLM endpoint candidates (vlm-color-baseline and vlm-color-improved)
  that decode the real base64 JPEG/PNG images sent by VLMEvalKit's LMDeployAPI.
- An OpenAI-compatible MCQ judge endpoint (mcq-judge-v1) that answers
  VLMEvalKit's OpenAIWrapper.working() probe and extracts the chosen option
  letter from ImageMCQDataset.evaluate_heuristic prompts.

No secrets enter the HEVAL container (allow_unauthenticated_judge=True).
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlmevalkit_micro_dataset import DATASET_NAME, write_micro_dataset  # noqa: E402


def _mean_rgb_from_data_url(url: str) -> tuple[float, float, float]:
    """Decode a data:image/...;base64,... payload into mean (R, G, B)."""
    _, _, b64 = url.partition(",")
    raw = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        pixels = list(im.getdata())
        n = max(len(pixels), 1)
        return (
            sum(p[0] for p in pixels) / n,
            sum(p[1] for p in pixels) / n,
            sum(p[2] for p in pixels) / n,
        )
    except ImportError:
        return (128.0, 128.0, 128.0)


def _classify_color(rgb: tuple[float, float, float], *, improved: bool) -> str:
    r, g, b = rgb
    if r > 150 and g > 150 and b < 100:
        return "Yellow" if improved else "Red"
    if r >= g and r >= b:
        return "Red"
    if b >= r and b >= g:
        return "Blue"
    return "Green" if improved else "Red"


def _judge_mcq_prompt(prompt: str) -> str:
    """Parse VLMEvalKit's multiple_choice.build_prompt Example 3 block."""
    if prompt.strip().lower().startswith("hello"):
        return "Hello! Judge endpoint ready."
    section = prompt.split("Example 3:")[-1] if "Example 3:" in prompt else prompt
    opt_match = re.search(r"Options:\s*(.*?)\nAnswer:", section, flags=re.S)
    ans_match = re.search(r"Answer:\s*(.*?)(?:\nYour output:|$)", section, flags=re.S)
    if not opt_match or not ans_match:
        return "Z"
    options_text = opt_match.group(1)
    answer_text = ans_match.group(1).strip().lower()
    options = re.findall(r"\b([A-D])\.\s*([^\n]+)", options_text)
    for letter, label in options:
        if label.strip().lower() in answer_text:
            return letter
    for letter, _ in options:
        if re.search(rf"\b{letter.lower()}\b", answer_text):
            return letter
    return "Z"


def start_vlm_and_judge_server(bind_host: str, port: int = 0) -> tuple[ThreadingHTTPServer, int, dict]:
    """Start a threaded OpenAI-compatible VLM + Judge HTTP server."""
    stats = {"vlm_calls": 0, "judge_calls": 0, "models_seen": []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model = str(body.get("model") or "")
            messages = body.get("messages") or []
            if model not in stats["models_seen"]:
                stats["models_seen"].append(model)

            if model.startswith("mcq-judge"):
                stats["judge_calls"] += 1
                text_parts = []
                for msg in messages:
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        text_parts.append(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get("type") == "text":
                                text_parts.append(str(item.get("text", "")))
                reply = _judge_mcq_prompt("\n".join(text_parts))
            else:
                stats["vlm_calls"] += 1
                image_url = None
                for msg in messages:
                    content = msg.get("content")
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get("type") == "image_url":
                                iu = item.get("image_url")
                                if isinstance(iu, dict) and iu.get("url"):
                                    image_url = str(iu["url"])
                if image_url:
                    rgb = _mean_rgb_from_data_url(image_url)
                    color = _classify_color(rgb, improved=("improved" in model))
                    reply = f"Looking at the image, the dominant color is {color}."
                else:
                    reply = "No image provided."

            payload = json.dumps({
                "id": "chatcmpl-vlm-smoke",
                "object": "chat.completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer((bind_host, port), _Handler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, actual_port, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--image", required=True, help="Digest-pinned vlmevalkit image")
    parser.add_argument("--python", default="/usr/bin/python3")
    parser.add_argument("--run-script", default="/opt/vlmevalkit/run.py",
                        help="Path to run.py inside image or {asset:vlmeval_script}")
    parser.add_argument("--stage-script", type=Path, default=None,
                        help="Optional host run.py path to stage as an immutable asset")
    parser.add_argument("--commit", default="e6fcedaf159a88bc504c7a6d2da947282ba0896f")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--local", action="store_true", help="Dry-run on LocalProcessBackend")
    parser.add_argument("--namespace", default="", help="Override rjob namespace (from site profile cpu_namespace)")
    parser.add_argument("--charged-group", default="", help="Override rjob charged group (from site profile cpu_charged_group)")
    parser.add_argument("--private-machine", default=None, help="Override rjob private_machine selector")
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--mem-gb", type=int, default=16)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--ready-timeout-s", type=int, default=300)
    args = parser.parse_args()

    from multivac_rsi.adapters import ArtifactStoreAdapter, ComputeClientAdapter
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.lease import Requester
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.evaluation_execution import _identity
    from multivac_rsi.evaluation_runtime import (
        EvaluationRuntimeContext, default_evaluation_registry, evaluation_backend_from_config,
    )
    from multivac_rsi.host import Host
    from multivac_rsi.site_profile import backend_site_options, load_site
    from multivac_rsi.spec import (
        BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table,
    )
    from multivac_rsi.task_evaluation import load_task_evaluation

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    lmu_dir = out / "lmudata"
    write_micro_dataset(lmu_dir, dataset_name=DATASET_NAME)
    lmu_sha = _identity(lmu_dir)

    site = load_site(args.site)
    bind_host = "127.0.0.1" if args.local else str(site.get("control_host") or "0.0.0.0")
    server, port, server_stats = start_vlm_and_judge_server(bind_host, 0)
    endpoint_root = f"http://{bind_host}:{port}/v1"

    assets = {"lmudata": {"source": str(lmu_dir), "sha256": lmu_sha}}
    script_ref = args.run_script
    if args.stage_script is not None:
        script_src = args.stage_script.resolve(strict=True)
        assets["vlmeval_script"] = {"source": str(script_src), "sha256": _identity(script_src)}
        script_ref = "{asset:vlmeval_script}"

    plugin = load_task_evaluation(f"vlmevalkit:{DATASET_NAME}", {
        "execution": "compute",
        "image": args.image,
        "python": args.python,
        "version": "0.1.0",
        "metrics": [f"{DATASET_NAME}.Overall", f"{DATASET_NAME}.color_recognition"],
        "lease": {"gpu": 0, "cpu": args.cpu, "mem_gb": args.mem_gb, "timeout_s": args.timeout_s + 120},
        "timeout_s": args.timeout_s,
        "ready_timeout_s": args.ready_timeout_s,
        "env": {"LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        "assets": assets,
        "vlmevalkit": {
            "commit": args.commit,
            "dependencies": {"vlmeval": "0.1.0", "rouge-score": "0.1.2"},
            "script": script_ref,
            "lmudata": "{asset:lmudata}",
            "judge": "mcq-judge-v1",
            "judge_base_url": endpoint_root,
            "judge_api_nproc": 2,
            "api_nproc": 2,
            "retry": 2,
            "judge_retry": 2,
        },
    })

    class _Intent:
        def to_dict(self):
            return {"evaluation": {"metrics": [
                {"id": f"{DATASET_NAME}.Overall", "direction": "maximize"},
                {"id": f"{DATASET_NAME}.color_recognition", "direction": "maximize"},
            ]}}
    class _HostPkg:
        run_intent = _Intent()
    class _Pkg:
        host = _HostPkg()
    class _Ctx:
        package = _Pkg()

    target_doc = plugin.prepare(_Ctx())

    spec = TaskSpec(
        task_id="fw-smoke-vlmevalkit",
        run_id=f"vlmevalkit-{int(time.time())}",
        goal="Verify VLMEvalKit Gate 2 HEVAL smoke and Gate 3 2-attempt RSI loop",
        domain="vlm",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=args.timeout_s * 3, gpu_s=0, llm_tokens=0,
                          lease_count=4, max_concurrent_leases=1),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )

    if args.local:
        backend = LocalProcessBackend(out / "units")
        backend_label = "local"
    else:
        from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
        rjob_opts = backend_site_options("rjob", site)
        rjob_opts["image"] = args.image
        if args.charged_group:
            rjob_opts["charged_group"] = args.charged_group
        if args.namespace:
            rjob_opts["namespace"] = args.namespace
            rjob_opts["ssh_namespace"] = args.namespace
        if args.private_machine is not None:
            rjob_opts["private_machine"] = args.private_machine
        rjob_opts["rsi_host_root"] = str(out)
        rjob_opts["job_prefix"] = "fw-smoke-vlmevalkit"
        rjob_opts["worker_python_by_image"] = {args.image: args.python}
        backend = RjobRlaunchBackend(**rjob_opts)
        backend_label = "rjob"

    run_root = out / "host_run"
    workroot = out / "workspace"
    workroot.mkdir(parents=True, exist_ok=True)
    host = Host.create(spec, backend, run_root)
    broker = None
    started = time.monotonic()
    receipt_summary = {
        "framework": "vlmevalkit",
        "backend": backend_label,
        "dataset": DATASET_NAME,
        "dataset_sha256": lmu_sha,
        "dataset_rows": 4,
        "gpu": 0,
        "ok": False,
        "attempts": [],
    }
    try:
        runtime_ctx = EvaluationRuntimeContext(
            compute=ComputeClientAdapter(host.host_compute()),
            artifacts=ArtifactStoreAdapter(host.artifacts),
            journal=host.trajectory_journal(),
            run_dir=host.run_dir,
        )
        eval_backend = evaluation_backend_from_config(
            target_doc,
            registry=default_evaluation_registry(),
            runtime_context=runtime_ctx,
        )
        broker = EvalBroker.open(
            None, workroot=workroot, run_dir=run_root,
            evaluation_backend=eval_backend, evaluation_target=target_doc,
            artifact_adapter=ArtifactStoreAdapter(host.artifacts),
        )
        rounds = [
            ("cand_v1.json", "vlm-color-baseline", "baseline VLM endpoint"),
            ("cand_v2.json", "vlm-color-improved", "improved VLM endpoint covering all 4 colors"),
        ]
        for filename, model_name, rationale in rounds:
            (workroot / filename).write_text(
                json.dumps({"model": model_name, "base_url": endpoint_root}, indent=2) + "\n",
                encoding="utf-8",
            )
            t0 = time.monotonic()
            status = broker.submit_attempt({
                "kind": "endpoint",
                "path": filename,
                "async": False,
                "rationale": rationale,
                "changed_surface": filename,
            }, requester=Requester.HOST)
            res = broker.last_result() or {}
            receipt_summary["attempts"].append({
                "attempt_id": status.get("attempt_id"),
                "candidate": filename,
                "model": model_name,
                "status": status.get("status"),
                "metrics": dict(res.get("metrics") or {}),
                "wall_s": round(time.monotonic() - t0, 2),
            })

        scores = [a["metrics"].get(f"{DATASET_NAME}.Overall") for a in receipt_summary["attempts"]]
        receipt_summary["evaluator_fingerprint"] = target_doc["evaluator_runtime"]["fingerprint"]
        receipt_summary["server_stats"] = server_stats
        receipt_summary["wall_s"] = round(time.monotonic() - started, 2)
        receipt_summary["score_progression"] = scores
        receipt_summary["ok"] = (
            len(scores) == 2
            and scores[0] == 0.5
            and scores[1] == 1.0
            and all(a["status"] == "completed" for a in receipt_summary["attempts"])
        )
    finally:
        if broker is not None:
            broker.close()
        host.close()
        server.shutdown()

    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt_summary, indent=2, sort_keys=True))
    return 0 if receipt_summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
