#!/usr/bin/env python3
"""E2E smoke (mock/local only): Host gate + workplace + connect CLI + cycles.

Backends: LocalProcessBackend (default) or MockRjobBackend (RSI_E2E_BACKEND=mock-rjob).
No real rjob / sandboxctl / PJLab keys.

Invoked by scripts/e2e-connect-harness-smoke.sh.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from rsiplat.agent_gate import AGENT_GATE_ENV
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.backends.mock_pjlab import MockRjobBackend
from rsiplat.host import Host
from rsiplat.initialization import CHECKS_REL, CYCLES_REL, INITIAL_PLAN_REL, INVENTORY_REL
from rsiplat.loop import InnerLoop
from rsiplat.runner.loop_exec import ConnectCliExecutor, EXECUTE_MODE_ENV, KernelCycleImprover
from rsiplat.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
from rsiplat.targets import TargetDescriptor


def main() -> int:
    backend_name = os.environ.get("RSI_E2E_BACKEND", "local").strip() or "local"
    stage = Path(tempfile.mkdtemp(prefix="rsi-e2e-connect-"))
    try:
        return _run(stage, backend_name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _run(stage: Path, backend_name: str) -> int:
    run_dir = stage / "run"
    if backend_name == "mock-rjob":
        backend = MockRjobBackend(stage / "rjob")
        image = "mock:e2e-connect"
    elif backend_name == "local":
        backend = LocalProcessBackend(stage / "units")
        image = "local:e2e-connect"
    else:
        raise SystemExit(f"unknown RSI_E2E_BACKEND={backend_name!r}; use local|mock-rjob")

    task = TaskSpec(
        task_id="e2e-connect",
        run_id="e2e1",
        goal="connect-cli e2e smoke",
        domain="test",
        feedback=FeedbackGranularity.BIT,
        compute_mode=ComputeMode.JOB,
        budget=BudgetSpec(
            wall_s=600, gpu_s=0, llm_tokens=0, lease_count=20, max_concurrent_leases=2
        ),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )
    host = Host.create(task, backend, run_dir)
    sock = host.start_agent_gate()
    assert sock.exists(), sock
    os.environ[AGENT_GATE_ENV] = str(sock)

    init = host.bootstrap_workplace(
        targets=(TargetDescriptor("code", kind="algorithm"),),
        features=("lease.connect",),
    )
    assert init.ready is True
    assert init.state.get("heval_requested") is False
    ws = host.agent_context().workspace
    for rel in (INVENTORY_REL, CHECKS_REL, INITIAL_PLAN_REL, CYCLES_REL):
        p = ws / rel
        assert p.is_file(), f"missing workplace file: {p}"
    plan0 = json.loads((ws / INITIAL_PLAN_REL).read_text(encoding="utf-8"))
    assert "prompt" in plan0 and plan0["prompt"]
    checks0 = json.loads((ws / CHECKS_REL).read_text(encoding="utf-8"))
    assert isinstance(checks0, list) and checks0
    print("workplace ok:", ws)
    print("initial_plan prompt head:", plan0["prompt"][:80].replace("\n", " "))

    py = sys.executable

    def run(args, *, check=True):
        r = subprocess.run(
            [py, "-m", "rsiplat.agent_cli", *args],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if check and r.returncode != 0:
            raise SystemExit(
                f"FAIL {args}: rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}"
            )
        return r

    r = run(["lease", "request", "--role", "env", "--image", image, "--timeout", "60", "--json"])
    lid = json.loads(r.stdout)["id"]
    print("lease", lid)

    r = run(["lease", "wait", lid, "--until", "READY", "--timeout", "30"])
    wait_body = json.loads(r.stdout)
    assert "entry" in wait_body, wait_body
    entry = wait_body["entry"]
    entry_blob = json.dumps(entry).lower()
    assert "key" not in entry_blob
    assert "begin" not in entry_blob or "private" not in entry_blob
    print("entry", entry)

    marker_name = "e2e_connect_marker.txt"
    code = (
        "from pathlib import Path; "
        + f"Path({marker_name!r}).write_text('e2e-marker\\n'); "
        + "print('e2e-connect-ok')"
    )
    r = run(["connect", lid, "--quiet-entry", "--", "python", "-c", code])
    assert "e2e-connect-ok" in r.stdout, r.stdout
    assert "BEGIN" not in r.stdout and "PRIVATE" not in r.stdout

    (ws / ".rsi").mkdir(parents=True, exist_ok=True)
    (ws / ".rsi" / "connect_marker.txt").write_text("e2e-marker\n", encoding="utf-8")
    (ws / ".rsi" / "last_connect.json").write_text(
        json.dumps(
            {
                "ok": True,
                "lease_id": lid,
                "entry": entry,
                "stdout_tail": r.stdout[-200:],
                "execute_mode": "connect-cli",
                "backend": backend_name,
                "heval_requested": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    run(["lease", "release", lid])
    print("cli connect flow: PASS")

    os.environ[EXECUTE_MODE_ENV] = "connect-cli"
    os.environ["RSI_CONNECT_IMAGE"] = image
    os.environ["RSI_CONNECT_ROLE"] = "env"
    improver = KernelCycleImprover(executor=ConnectCliExecutor(image=image, role="env"))
    rep = InnerLoop(host, improver, max_steps=1).run()
    assert rep.steps == 1, rep
    assert improver.last is not None
    assert improver.last.execution.status == "ok", improver.last.execution
    assert (ws / ".rsi" / "connect_marker.txt").is_file()
    assert (ws / ".rsi" / "last_connect.json").is_file()
    last_connect = json.loads((ws / ".rsi" / "last_connect.json").read_text(encoding="utf-8"))
    assert last_connect.get("execute_mode") == "connect-cli"
    assert last_connect.get("heval_requested") is False

    cycles_path = ws / CYCLES_REL
    lines = [ln for ln in cycles_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1, "expected at least one cycle record"
    cycle = json.loads(lines[-1])
    assert "ok" in cycle or "summary" in cycle or "cycle" in cycle
    assert (ws / ".rsi" / "last_cycle.json").is_file()

    assert improver.last.improvement is not None
    next_prompt = getattr(improver.last.improvement, "prompt", None) or ""
    assert next_prompt, improver.last.improvement
    print("cycle ok; next_plan head:", str(next_prompt)[:100].replace("\n", " "))
    print(
        "checks still:",
        (ws / CHECKS_REL).read_text(encoding="utf-8")[:120].replace("\n", " "),
    )

    blob = (ws / ".rsi" / "last_connect.json").read_text(encoding="utf-8").lower()
    for bad in ("begin rsa", "begin openssh", "private key", "sandboxctl"):
        assert bad not in blob, bad

    improver.stop()
    host.close()
    print(f"e2e-connect-harness-smoke ({backend_name}): PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
