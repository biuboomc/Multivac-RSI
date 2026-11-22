#!/usr/bin/env bash
# Smoke: mock-rjob + mock-sandbox provision → echo → copy → destroy.
# No rjob / sandboxctl. Exit 0 on success.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
fi
STAGE="${TMPDIR:-/tmp}/rsi-mock-pjlab-smoke-$$"
mkdir -p "$STAGE"
cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT

"$PY" - <<PY
from pathlib import Path
import sys

from multivac_rsi.compute.backend import BackendState, NetworkMode, Policy, ResolvedLease
from multivac_rsi.compute.backends.mock_pjlab import MockOpenSandboxBackend, MockRjobBackend
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role, new_lease_id

stage = Path("$STAGE")

def req():
    return ResolvedLease(
        id=new_lease_id(),
        spec=LeaseSpec(role=Role.ENV, image="mock:smoke", timeout_s=60, gpu=0),
        requester=Requester.HOST,
        task_id="smoke",
        run_id="smoke",
        policy=Policy(network=NetworkMode.OPEN, env={"MULTIVAC_RSI_SMOKE": "1"}),
    )

def wait(b, h):
    for _ in range(50):
        if b.status(h) == BackendState.RUNNING:
            return
    raise SystemExit(f"not running: {b.status(h)}")

def roundtrip(name, backend):
    h = backend.provision(req())
    wait(backend, h)
    r = backend.exec(h, ["python", "-c", "print('ok-'+__import__('os').environ.get('MULTIVAC_RSI_SMOKE',''))"],
                     {"MULTIVAC_RSI_SMOKE": "1"}, 30)
    assert r.exit_code == 0 and "ok-1" in r.stdout, (name, r)
    src = stage / f"{name}-in.txt"
    src.write_text("payload")
    backend.copy_in(h, str(src), "/job/in.txt")
    out = stage / f"{name}-out"
    backend.copy_out(h, "/job/in.txt", str(out))
    assert (out / "in.txt").read_text() == "payload", name
    u = backend.usage(h)
    assert u.gpu_s is None and u.gpu_idle_s is None, name
    # Ensure we never spawned real CLIs in this process tree via argv checks in logs
    logs = "\\n".join(backend.logs(h))
    assert "sandboxctl" not in logs and " rjob " not in f" {logs} "
    rep = backend.destroy(h)
    assert backend.status(h) == BackendState.GONE
    print(f"{name}: ok handle={h} final={rep.final_state.value} wall={u.wall_s}")

roundtrip("mock-rjob", MockRjobBackend(stage / "rjob"))
roundtrip("mock-sandbox", MockOpenSandboxBackend(stage / "sbx"))
print("mock-pjlab-smoke: PASS")
PY
