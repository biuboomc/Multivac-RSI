"""Offline solver actor. This file receives prompts, never gold or credentials."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def require_offline_boundary():
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    caps = {name: int(status[name].strip(), 16) for name in ("CapEff", "CapPrm", "CapInh", "CapAmb")}
    interfaces = [line.split(":")[0].strip() for line in Path("/proc/self/net/dev").read_text().splitlines() if ":" in line]
    routes = [line for line in Path("/proc/self/net/route").read_text().splitlines()[1:] if line.strip()]
    credentials = ("RSI_SOLVER_KEY", "RSI_DRIVER_KEY", "RSI_LLM_API_KEY", "OPENAI_API_KEY",
                   "BRAINPP_ACCESS_KEY_ID", "BRAINPP_SECRET_ACCESS_KEY", "SSH_AUTH_SOCK")
    try:
        with Path(__file__).open("ab"):
            pass
        protected = False
    except PermissionError:
        protected = True
    snapshot = {"capabilities": caps, "no_new_privileges": int(status["NoNewPrivs"].strip()),
        "interfaces": interfaces, "route_rows": len(routes), "protected_program": protected,
        "credentials_absent": not any(os.environ.get(name) for name in credentials),
        "uid": os.getuid(), "network_namespace": os.readlink("/proc/self/ns/net")}
    if (any(caps.values()) or snapshot["no_new_privileges"] != 1 or interfaces != ["lo"]
            or routes or not protected or not snapshot["credentials_absent"]):
        raise RuntimeError("solver offline/protected execution boundary is incomplete")
    return snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rpc-timeout", type=int, default=7200)
    parser.add_argument("--require-boundary", action="store_true")
    args = parser.parse_args()
    if args.require_boundary:
        print("RSI_SOLVER_BOUNDARY " + json.dumps(require_offline_boundary()), flush=True)
    # Import only the protected transport bundle, not research workspace code.
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from rsiplat.tool_rpc import FileToolRpcClient
    source_sha = hashlib.sha256(args.solver.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location("frozen_solver", args.solver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = FileToolRpcClient(args.queue)
    try:
        rows = json.loads(args.inputs.read_text(encoding="utf-8"))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            for row in rows:
                def model_call(prompt):
                    return client.call("model.complete", {"index": row["index"], "prompt": prompt},
                                       timeout_s=args.rpc_timeout)
                answer = module.solve(row["prompt"], model_call)
                if not isinstance(answer, str) or len(answer) > 100_000:
                    raise ValueError("solver must return a bounded answer string")
                output.write(json.dumps({"index": row["index"], "answer": answer,
                                         "solver_sha256": source_sha}) + "\n")
                output.flush()
                print(json.dumps({"completed": row["index"] + 1, "total": len(rows)}), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
