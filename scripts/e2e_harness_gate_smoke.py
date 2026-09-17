#!/usr/bin/env python3
"""E2E smoke (Option A): harness session initiates lease/connect via gate.

Proves product execute = HarnessExecutor; ConnectCliExecutor is NOT used.
Mock/local only — no real rjob / sandboxctl / PJLab keys.

Invoked by scripts/e2e-harness-gate-smoke.sh.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from rsiplat.agent_gate import AGENT_GATE_ENV
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.backends.mock_pjlab import MockRjobBackend
from rsiplat.host import Host
from rsiplat.initialization import CHECKS_REL, CYCLES_REL, INITIAL_PLAN_REL, INVENTORY_REL
from rsiplat.loop import InnerLoop
from rsiplat.runner import PLATFORM_COMPUTE_SKILL, HarnessExecutor, KernelCycleImprover
from rsiplat.runner.loop_exec import EXECUTE_MODE_ENV
from rsiplat.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
from rsiplat.targets import TargetDescriptor


def main() -> int:
    backend_name = os.environ.get("RSI_E2E_BACKEND", "local").strip() or "local"
    stage = Path(tempfile.mkdtemp(prefix="rsi-e2e-harness-gate-"))
    try:
        return _run(stage, backend_name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _run(stage: Path, backend_name: str) -> int:
    run_dir = stage / "run"
    if backend_name == "mock-rjob":
        backend = MockRjobBackend(stage / "rjob")
        image = "mock:e2e-harness-gate"
    elif backend_name == "local":
        backend = LocalProcessBackend(stage / "units")
        image = "local:e2e-harness-gate"
    else:
        raise SystemExit(f"unknown RSI_E2E_BACKEND={backend_name!r}; use local|mock-rjob")

    # Product default: harness (explicitly clear connect-cli scaffold mode).
    os.environ.pop(EXECUTE_MODE_ENV, None)
    os.environ.pop("RSI_HARNESS_IN_WORK", None)
    os.environ["RSI_HARNESS"] = "stub"
    os.environ["RSI_STUB_COMPUTE_SMOKE"] = "1"
    os.environ["RSI_CONNECT_IMAGE"] = image
    os.environ["RSI_CONNECT_ROLE"] = "env"

    task = TaskSpec(
        task_id="e2e-harness-gate",
        run_id="e2e-hg1",
        goal="harness-side lease/connect smoke",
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
    print("workplace ok:", ws)
    print("gate:", sock)

    improver = KernelCycleImprover("stub", checks=())
    assert isinstance(improver.executor, HarnessExecutor), type(improver.executor)
    assert type(improver.executor).__name__ == "HarnessExecutor"
    rep = InnerLoop(host, improver, max_steps=1).run()
    assert rep.steps == 1, rep
    assert improver.last is not None
    assert improver.last.execution.status == "ok", improver.last.execution
    meta = improver.last.execution.messages[-1].meta
    assert meta.get("initiated_from") == "stub-harness", meta
    assert meta.get("platform_skill") is True

    skill_path = ws / "harness" / "stub" / "skills" / PLATFORM_COMPUTE_SKILL
    assert skill_path.is_file(), skill_path
    assert "rsiplat lease" in skill_path.read_text(encoding="utf-8")

    last = json.loads((ws / ".rsi" / "last_connect.json").read_text(encoding="utf-8"))
    assert last.get("execute_mode") == "harness"
    assert last.get("initiated_from") == "stub-harness"
    assert last.get("heval_requested") is False
    assert "begin" not in json.dumps(last.get("entry") or {}).lower()
    assert (ws / ".rsi" / "connect_marker.txt").read_text(encoding="utf-8").startswith(
        "harness-side-ok"
    )

    lines = [ln for ln in (ws / CYCLES_REL).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    assert improver.last.improvement is not None
    print("harness-side connect: PASS lease=", last.get("lease_id"))
    print("skill loaded:", skill_path)
    print(f"e2e-harness-gate-smoke ({backend_name}): PASS")
    improver.stop()
    host.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
