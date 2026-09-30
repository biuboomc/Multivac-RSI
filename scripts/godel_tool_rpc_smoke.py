#!/usr/bin/env python3
"""Infrastructure probe: a disconnected container calls a Host-held model.

This is not a Gödel benchmark or an Agent-authored improvement attempt.
Credentials are read only from the explicitly supplied authorized process and
never passed into the container, queue, command line, or output.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rsiplat.tool_rpc import FileToolRpcHost


WORKER = r'''
import importlib.util, json, os
from pathlib import Path
spec = importlib.util.spec_from_file_location("worker_rpc", "/worker_rpc.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
client = module.FileToolRpcClient(Path("/queue"))
try:
    text = client.call("model.generate", {"prompt": "Return exactly RPC_OK."})
    print(json.dumps({
        "model_text": text,
        "interfaces": [line.split(":")[0].strip() for line in Path("/proc/net/dev").read_text().splitlines() if ":" in line],
        "route_rows": len(Path("/proc/net/route").read_text().splitlines()) - 1,
        "credential_env_absent": all(not os.environ.get(k) for k in ("RSI_LLM_API_KEY", "OPENAI_API_KEY", "RSI_AGENT_GATE_TOKEN")),
    }))
finally:
    client.close()
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-from-pid", type=int, required=True)
    parser.add_argument("--key-env", default="RSI_LLM_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args()
    if "@sha256:" not in args.image:
        parser.error("probe image must be digest pinned")
    if args.max_tokens < 1:
        parser.error("max tokens must be positive")
    key = next((item.split("=", 1)[1] for item in
                Path(f"/proc/{args.key_from_pid}/environ").read_text().split("\0")
                if item.startswith(args.key_env + "=")), None)
    if not key:
        parser.error("authorized process has no specified credential")
    usage = []
    finish_reasons = []

    def generate(params):
        if set(params) != {"prompt"} or not isinstance(params["prompt"], str):
            raise ValueError("unexpected model request fields")
        payload = {"model": args.model, "messages": [{"role": "user", "content": params["prompt"]}],
                   "temperature": 0, "max_tokens": args.max_tokens}
        request = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(), headers={"Authorization": "Bearer " + key,
                                                       "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=7200) as response:
            result = json.load(response)
        usage.append(result.get("usage", {}))
        finish_reasons.append(result["choices"][0].get("finish_reason"))
        return result["choices"][0]["message"]["content"]

    args.evidence_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="godel-rpc-probe-") as directory:
        root = Path(directory)
        host = FileToolRpcHost(root / "queue", args.evidence_dir / "rpc_audit",
                               {"model.generate": generate}, max_calls=1, max_concurrent=1)
        stop = threading.Event()
        thread = threading.Thread(target=host.serve, args=(stop,), daemon=True)
        thread.start()
        name = "godel-rpc-probe-" + uuid.uuid4().hex[:12]
        command = ["sudo", "-n", "docker", "run", "--rm", "--name", name,
                   "--network", "none", "--read-only", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "--memory", "512m", "--cpus", "1",
                   "--user", "65534:65534", "--env", "PYTHONDONTWRITEBYTECODE=1",
                   "--mount", f"type=bind,src={root / 'queue'},dst=/queue",
                   "--mount", f"type=bind,src={Path(__file__).resolve().parents[1] / 'src/rsiplat/tool_rpc.py'},dst=/worker_rpc.py,readonly",
                   "--entrypoint", "python3", args.image, "-c", WORKER]
        try:
            executed = subprocess.run(command, capture_output=True, text=True, timeout=7320)
        finally:
            subprocess.run(["sudo", "-n", "docker", "rm", "-f", name], capture_output=True)
            stop.set(); thread.join(); host.close()
        observed = json.loads(executed.stdout) if executed.returncode == 0 else {}
        text = observed.get("model_text")
        passed = (executed.returncode == 0 and isinstance(text, str) and text.strip() == "RPC_OK"
                  and observed.get("interfaces") == ["lo"] and observed.get("route_rows") == 0
                  and observed.get("credential_env_absent") is True and len(usage) == 1)
        receipt = {"passed": passed, "worker_exit_code": executed.returncode,
                   "observed": observed, "usage": usage, "image": args.image,
                   "model": args.model, "finish_reasons": finish_reasons,
                   "max_tokens": args.max_tokens, "benchmark_run": False}
        (args.evidence_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
        if not passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
