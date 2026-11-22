#!/usr/bin/env bash
# Smoke: Host + LocalProcessBackend agent gate + CLI request→exec→release.
# No Docker / rjob / sandboxctl. Exit 0 on success.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
fi
STAGE="${TMPDIR:-/tmp}/rsi-agent-cli-smoke-$$"
mkdir -p "$STAGE"
cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT

"$PY" - <<PY
import json, os, subprocess, sys, time
from pathlib import Path

from multivac_rsi.agent_gate import AGENT_GATE_ENV
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table

stage = Path("$STAGE")
run_dir = stage / "run"
backend = LocalProcessBackend(stage / "units")
task = TaskSpec(
    task_id="smoke-cli", run_id="s1", goal="agent-cli smoke", domain="test",
    feedback=FeedbackGranularity.BIT, compute_mode=ComputeMode.INTERACTIVE_WORKER,
    budget=BudgetSpec(wall_s=600, gpu_s=0, llm_tokens=0, lease_count=20, max_concurrent_leases=2),
    roles=dev_open_role_table(train_gpu=0), isolation_label="dev-open",
)
host = Host.create(task, backend, run_dir)
sock = host.start_agent_gate()
assert sock.exists(), sock
os.environ[AGENT_GATE_ENV] = str(sock)

py = sys.executable

def run(args):
    r = subprocess.run([py, "-m", "multivac_rsi.agent_cli", *args], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"FAIL {args}: rc={r.returncode}\\nstdout={r.stdout}\\nstderr={r.stderr}")
    return r

r = run(["lease", "request", "--role", "env", "--image", "local:smoke", "--timeout", "60", "--json"])
lid = json.loads(r.stdout)["id"]
print("lease", lid)
r = run(["lease", "wait", lid, "--until", "READY", "--timeout", "15"])
wait_body = json.loads(r.stdout)
assert "entry" in wait_body, wait_body
entry = wait_body["entry"]
assert entry.get("protocol") in ("local", "ssh"), entry
assert "key" not in json.dumps(entry).lower()
print("entry", entry)
r = run(["connect", lid, "--quiet-entry", "--", "python", "-c", "print('smoke-ok')"])
assert "smoke-ok" in r.stdout, r.stdout
assert "BEGIN" not in r.stdout and "PRIVATE" not in r.stdout
# interactive Session (WORKER / allow_session) — not Host bash -i
r_w = run(["lease", "request", "--role", "worker", "--image", "local:smoke-w", "--timeout", "60", "--json"])
wid = json.loads(r_w.stdout)["id"]
run(["lease", "wait", wid, "--until", "READY", "--timeout", "15"])
r_i = subprocess.run(
    [py, "-m", "multivac_rsi.agent_cli", "connect", wid],
    input="python -c \"print('interactive-ok')\"\nexit\n",
    capture_output=True, text=True, timeout=60,
)
assert r_i.returncode == 0, (r_i.returncode, r_i.stdout, r_i.stderr)
assert "interactive-ok" in r_i.stdout, r_i.stdout
assert "session-mediated" in r_i.stderr.lower() or "connected" in r_i.stderr.lower()
assert "bash -i" not in r_i.stderr.lower()
run(["lease", "release", wid])
# legacy exec still works
r = run(["lease", "exec", lid, "--", "python", "-c", "print('exec-ok')"])
assert "exec-ok" in r.stdout, r.stdout
src = host.workspace / "in.txt"
src.write_text("hello")
run(["lease", "put", lid, str(src), "/job/in.txt"])
out = host.workspace / "out.txt"
run(["lease", "get", lid, "/job/in.txt", "--out", str(out)])
assert out.read_text() == "hello"
# outside-sandbox put must fail
outside = stage / "outside.txt"
outside.write_text("nope")
r_bad = subprocess.run(
    [py, "-m", "multivac_rsi.agent_cli", "lease", "put", lid, str(outside), "/job/x"],
    capture_output=True, text=True, timeout=30,
)
assert r_bad.returncode != 0 and "LeaseRejected" in r_bad.stderr, (r_bad.returncode, r_bad.stderr)
run(["lease", "logs", lid])
run(["lease", "release", lid])
# rejected path
r = subprocess.run(
    [py, "-m", "multivac_rsi.agent_cli", "lease", "request", "--role", "heval", "--image", "x", "--timeout", "5"],
    capture_output=True, text=True, timeout=30,
)
assert r.returncode == 2, (r.returncode, r.stderr)
assert "LeaseRejected" in r.stderr
host.close()
print("agent-cli-smoke: PASS")
PY
