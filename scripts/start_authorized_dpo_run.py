#!/usr/bin/env python3
"""Start DPO main Agent with an authorized API key received on stdin only."""
import json
import argparse
import os
from pathlib import Path
import secrets
import subprocess
import sys
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if not all(os.environ.get(name) for name in ("KUBEBRAIN_CLUSTER_ENTRY", "KUBEBRAIN_NAMESPACE")):
        raise SystemExit("source /etc/profile.d/ssh-init.sh before launching this rjob controller")
    key = sys.stdin.readline().strip()
    if not key:
        raise SystemExit("missing stdin API key")
    repo = Path(__file__).resolve().parents[1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path("/home/account/ai4ai-dpo-private/runs") / f"agent-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(repo / "src"),
        "PYTHONUNBUFFERED": "1",
        "RSI_CODEX_MODEL": "gemini-3.8-flash",
        "OPENAI_MODEL": "gemini-3.8-flash",
        "RSI_CODEX_BASE_URL": "http://203.0.113.10:3888/v1",
        "OPENAI_BASE_URL": "http://203.0.113.10:3888/v1",
        "RSI_LLM_API_KEY": key,
        "OPENAI_API_KEY": key,
        "RSI_AGENT_GATE_TOKEN": secrets.token_urlsafe(32),
    })
    cmd = [sys.executable, str(repo / "scripts/ai4ai_dpo_agent_cpu_launch.py"),
           "--run-dir", str(run_dir), "--harness", "codex",
           "--formal-rsi-name", "ai4ai-dpo-formal-20260929-a",
           "--gate-endpoint", "tcp://0.0.0.0:9403",
           "--advertise-host", "198.51.100.11"]
    if args.resume_from:
        cmd.extend(["--resume-from", str(args.resume_from)])
    log_path = run_dir / "host-launch.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=repo, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    env.pop("RSI_LLM_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    del key
    receipt = {"pid": proc.pid, "run_dir": str(run_dir), "log": str(log_path)}
    (run_dir / "controller.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
