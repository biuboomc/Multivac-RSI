#!/usr/bin/env python3
"""Check GPFS tool transport from a privilege-dropped H worker.

This is an infrastructure echo, with no provider or benchmark invocation.
It does not establish that an existing worker has Agent-only data mounts.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rsiplat.tool_rpc import FileToolRpcHost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    parser.add_argument("--host-queue", type=Path, required=True)
    parser.add_argument("--worker-queue", required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--worker-python", default="/opt/conda/bin/python3")
    parser.add_argument("--ssh-key", default="/home/account/.ssh/id_ed25519")
    args = parser.parse_args()
    worker_queue = Path(args.worker_queue)
    if (args.worker.startswith("-") or not args.worker_queue.startswith("/workspace/mount_space/")
            or ".." in worker_queue.parts or not worker_queue.name.startswith("rpc-probe-")
            or args.host_queue.name != worker_queue.name):
        parser.error("invalid probe worker or queue")
    if args.host_queue.exists():
        parser.error("probe queue must be new")
    args.evidence_dir.mkdir(parents=True, exist_ok=False)
    options = ["-i", args.ssh_key, "-o", "IdentitiesOnly=yes", "-o", "ClearAllForwardings=yes",
               "-o", "UpdateHostKeys=no", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=25"]
    root = Path(__file__).resolve().parents[1]
    for source, target in (("isolated_exec.py", "godel_guard_probe.py"), ("tool_rpc.py", "godel_rpc_probe.py")):
        subprocess.run(["scp", *options, str(root / "src/rsiplat" / source),
                        args.worker + ":/job/" + target], check=True)
    # The allocated RSI root can be root-owned. Create only this new probe
    # queue in the trusted worker setup, not the model/data asset directory.
    subprocess.run(["ssh", "-n", *options, args.worker,
                    shlex.join(["/bin/mkdir", "-m", "0777", "--", args.worker_queue])], check=True)
    calls = []
    def echo(params):
        if params != {"ping": "GPFS_RPC_OK"}:
            raise ValueError("unexpected echo payload")
        calls.append(params)
        return "GPFS_RPC_OK"
    host = FileToolRpcHost(args.host_queue, args.evidence_dir / "rpc_audit",
                           {"probe.echo": echo}, max_calls=1, max_concurrent=1)
    stop = threading.Event()
    thread = threading.Thread(target=host.serve, args=(stop,), daemon=True)
    thread.start()
    actor = f'''import importlib.util,json,os
from pathlib import Path
spec=importlib.util.spec_from_file_location("probe_rpc","/job/godel_rpc_probe.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
client=module.FileToolRpcClient(Path({args.worker_queue!r}))
try:
 result=client.call("probe.echo",{{"ping":"GPFS_RPC_OK"}})
 print(json.dumps({{"result":result,"uid":os.geteuid(),"credential_env_absent":all(not os.environ.get(k) for k in ("RSI_LLM_API_KEY","OPENAI_API_KEY","RSI_AGENT_GATE_TOKEN","BRAIN_DAEMON_JUPYTER_TOKEN"))}}))
finally:client.close()
'''
    remote = shlex.join([args.worker_python, "-I", "/job/godel_guard_probe.py", "--",
                         args.worker_python, "-I", "-c", actor])
    try:
        executed = subprocess.run(["ssh", "-n", *options, args.worker, remote],
                                  capture_output=True, text=True, timeout=7320)
    finally:
        stop.set(); thread.join(); host.close()
    (args.evidence_dir / "worker.stdout").write_text(executed.stdout)
    (args.evidence_dir / "worker.stderr").write_text(executed.stderr)
    lines = executed.stdout.splitlines()
    boundary = next((json.loads(line.removeprefix("RSI_ISOLATION_BOUNDARY "))
                     for line in lines if line.startswith("RSI_ISOLATION_BOUNDARY ")), {})
    observed = json.loads(lines[-1]) if executed.returncode == 0 else {}
    passed = (executed.returncode == 0 and observed.get("result") == "GPFS_RPC_OK"
              and observed.get("credential_env_absent") is True and observed.get("uid") == 65534
              and len(calls) == 1 and boundary.get("no_new_privileges") == 1)
    receipt = {"passed": passed, "worker_exit_code": executed.returncode,
               "observed": observed, "boundary": boundary, "host_calls": len(calls),
               "scope": "GPFS RPC and kernel boundary only; no benchmark/provider or Agent-only mount verification"}
    (args.evidence_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
