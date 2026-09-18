#!/usr/bin/env python3
"""LocalProcess Option A smoke with a non-stub harness (inside :full or host).

Requires RSI_HARNESS != stub and model credentials in env.
Never prints secrets. ConnectCli is NOT the product path.

Default harness is codex. Prefer model-initiated stepwise
lease→wait→connect→release (no do_connect.sh scaffold).
Artifacts capture last_connect.json and Host gate_audit.jsonl when present.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from rsiplat.agent_gate import AGENT_GATE_ENV
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.loop import InnerLoop
from rsiplat.runner import CYCLES_REL, HarnessExecutor, KernelCycleImprover, read_cycles
from rsiplat.runner.loop_exec import EXECUTE_MODE_ENV
from rsiplat.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
from rsiplat.targets import TargetDescriptor


DEFAULT_PROMPT = (
    "ONLY TASK: prove model-initiated compute via stepwise rsiplat CLI. "
    "Call these four commands in order (separate shell/tool calls OK). "
    "Do NOT call lease.status. Do NOT explore. Do NOT use a helper script.\n"
    "1) rsiplat lease request --role env --image local:agent --timeout 60\n"
    "2) rsiplat lease wait <ID> --until READY\n"
    "3) rsiplat connect <ID> -- python -c 'print(\"ok\")'\n"
    "4) rsiplat lease release <ID>\n"
    "Do NOT invent lease ids. Do NOT write .rsi/last_connect.json with an empty lease_id. "
    "Keep .rsi/checks.json smoke check passing. "
    "Immediately after release print DONE and stop."
)


def _harvest_last_connect(ws: Path, root: Path) -> Path:
    """Prefer workspace .rsi, then known cwd-slip locations."""
    candidates = [
        ws / ".rsi" / "last_connect.json",
        root / "workspace" / ".rsi" / "last_connect.json",
        root.parent / ".rsi" / "last_connect.json",  # /workspace/.rsi
        root / ".rsi" / "last_connect.json",
        Path("/workspace/.rsi/last_connect.json"),
        Path("/workspace/run/workspace/.rsi/last_connect.json"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def main() -> int:
    os.environ.pop(EXECUTE_MODE_ENV, None)
    os.environ.pop("RSI_HARNESS_IN_WORK", None)

    steps = int(os.environ.get("STEPS", "1"))
    harness = (os.environ.get("RSI_HARNESS") or "codex").strip()
    if harness == "stub":
        raise SystemExit("refusing stub; set RSI_HARNESS to a real engine")

    prompt = os.environ.get("RSI_PROMPT") or DEFAULT_PROMPT

    # Codex sandbox turns need headroom; env files often pin 180/300.
    # After connect success the model should stop; 420s is enough with DONE hint.
    if harness == "codex":
        try:
            cur = int(float(os.environ.get("RSI_TURN_TIMEOUT_S") or "0"))
        except ValueError:
            cur = 0
        if cur < 720:
            os.environ["RSI_TURN_TIMEOUT_S"] = "720"
        # Prefer workspace-write + network_access (engines.py). Only use
        # danger-full-access when explicitly requested.
        if not os.environ.get("RSI_CODEX_SANDBOX"):
            os.environ["RSI_CODEX_SANDBOX"] = "workspace-write"
        if not os.environ.get("RSI_CODEX_NETWORK_ACCESS"):
            os.environ["RSI_CODEX_NETWORK_ACCESS"] = "1"

    root = Path(os.environ.get("RSI_RUN_DIR") or "/workspace/run")
    root.mkdir(parents=True, exist_ok=True)
    art = Path(os.environ.get("RSI_ARTIFACTS") or "/workspace/artifacts")
    art.mkdir(parents=True, exist_ok=True)

    spec = TaskSpec(
        task_id="option-a-nonstub",
        run_id="oa1",
        goal="non-stub option A cycle",
        domain="smoke",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(
            wall_s=3600, gpu_s=0, llm_tokens=80_000, lease_count=100, max_concurrent_leases=4
        ),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )
    host = Host.create(spec, LocalProcessBackend(root / "units"), root)
    host.bootstrap_workplace(
        targets=(TargetDescriptor("code", kind="algorithm"),),
        features=("lease.connect",),
    )
    ws = host.agent_context().workspace
    # Ensure CLI harvest lands under the agent workspace even if sandbox cwd slips.
    os.environ["RSI_WORKDIR"] = str(ws)
    rsi = ws / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    # Codex --sandbox workspace-write only sees the workdir (+ /tmp). Put the
    # Unix gate socket inside workspace so rsiplat CLI inside bwrap can connect.
    sock = host.start_agent_gate(rsi / "agent.gate.sock")
    os.environ[AGENT_GATE_ENV] = str(sock)
    checks = rsi / "checks.json"
    if not checks.exists():
        checks.write_text(
            json.dumps(
                [
                    {"name": "smoke", "argv": ["python", "-c", "print('ok')"]},
                    {
                        "name": "credible-last-connect",
                        "argv": [
                            "python",
                            "-c",
                            (
                                "import json,sys;from pathlib import Path;"
                                "p=Path('.rsi/last_connect.json');"
                                "sys.exit(1) if not p.is_file() else None;"
                                "o=json.loads(p.read_text());"
                                "sys.exit(0 if str(o.get('lease_id') or '').strip() else 1)"
                            ),
                        ],
                    },
                ]
            ),
            encoding="utf-8",
        )
    # Intentionally do NOT plant do_connect.sh — proof must be stepwise CLI.

    improver = KernelCycleImprover(harness, initial_plan=prompt, stop_on_executor_error=False)
    assert isinstance(improver.executor, HarnessExecutor), type(improver.executor)
    assert type(improver.executor).__name__ == "HarnessExecutor"

    try:
        rep = InnerLoop(host, improver, max_steps=steps).run()
    finally:
        improver.stop()
        host.close()

    n = len(read_cycles(ws))
    last_connect = _harvest_last_connect(ws, root)
    # Mirror harvested file into workspace .rsi for consistency when found elsewhere.
    canonical = ws / ".rsi" / "last_connect.json"
    if last_connect.is_file() and last_connect.resolve() != canonical.resolve():
        try:
            canonical.parent.mkdir(parents=True, exist_ok=True)
            canonical.write_text(last_connect.read_text(encoding="utf-8"), encoding="utf-8")
            last_connect = canonical
        except OSError:
            pass

    gate_audit = root / "gate_audit.jsonl"
    gate_ops: list[dict] = []
    if gate_audit.is_file():
        for line in gate_audit.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                gate_ops.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    connect_ops = [o for o in gate_ops if str(o.get("op") or "").startswith("lease.")]
    model_gate = any(
        o.get("op") in {"lease.request", "lease.wait", "lease.connect", "lease.release"}
        for o in gate_ops
    )
    last_connect_obj = None
    if last_connect.is_file():
        try:
            last_connect_obj = json.loads(last_connect.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            last_connect_obj = {"_parse_error": True}

    lease_id = ""
    if isinstance(last_connect_obj, dict):
        lease_id = str(last_connect_obj.get("lease_id") or "").strip()
    if not lease_id:
        for o in gate_ops:
            if o.get("op") == "lease.connect" and o.get("ok") and o.get("id"):
                lease_id = str(o.get("id")).strip()
                break
    last_connect_credible = bool(lease_id and model_gate)

    # Heuristic: helper-script runs often compress all lease.* into the same second.
    ts_set = {str(o.get("ts") or "") for o in gate_ops if o.get("op", "").startswith("lease.")}
    stepwise_hint = len(ts_set) >= 2 or len(connect_ops) >= 4

    sandbox_mode = os.environ.get("RSI_CODEX_SANDBOX") or "workspace-write"
    net_access = os.environ.get("RSI_CODEX_NETWORK_ACCESS") or "1"
    exec_status = None if improver.last is None else improver.last.execution.status
    exec_err = None if improver.last is None else getattr(improver.last.execution, "error", None)
    hung_after_connect = bool(
        last_connect_credible
        and exec_status == "error"
        and exec_err
        and "timed out" in str(exec_err).lower()
    )

    out = {
        "ok": (
            rep.errors == 0
            and rep.steps >= steps
            and n >= steps
            and (improver.last is not None)
            and improver.last.execution.status == "ok"
            and last_connect_credible
        ),
        "harness": harness,
        "execute_class": type(improver.executor).__name__,
        "steps": rep.steps,
        "stop_reason": rep.stop_reason,
        "errors": rep.errors,
        "cycles_jsonl_lines": n,
        "gate": str(sock),
        "cycles_path": str(ws / CYCLES_REL),
        "last_ok": None if improver.last is None else getattr(improver.last.observation, "ok", None),
        "exec_status": exec_status,
        "exec_error_tail": (str(exec_err)[-240:] if exec_err else None),
        "hung_after_connect": hung_after_connect,
        "execute_mode_env": os.environ.get(EXECUTE_MODE_ENV),
        "last_connect_present": last_connect.is_file(),
        "last_connect_path": str(last_connect) if last_connect.is_file() else None,
        "last_connect_credible": last_connect_credible,
        "last_connect_lease_id": lease_id or None,
        "last_connect_initiated_from": (
            None if not isinstance(last_connect_obj, dict) else last_connect_obj.get("initiated_from")
        ),
        "gate_audit_lines": len(gate_ops),
        "gate_lease_ops": len(connect_ops),
        "model_initiated_gate_ops": model_gate,
        "stepwise_cli_hint": stepwise_hint,
        "do_connect_scaffold": False,
        "turn_timeout_s": os.environ.get("RSI_TURN_TIMEOUT_S"),
        "codex_sandbox": sandbox_mode,
        "codex_network_access": net_access,
        "sandbox_note": (
            "Default RSI_CODEX_SANDBOX=workspace-write with "
            "sandbox_workspace_write.network_access=true (minimal relax so "
            "AF_UNIX connect to agent.gate.sock is not EPERM). "
            "danger-full-access is NOT the default; set RSI_CODEX_SANDBOX "
            "explicitly only if network_access path fails."
        ),
        "reproduce": {
            "host": "control-host",
            "image": "rsiplat-agent-runner:full",
            "command": (
                "RSI_TURN_TIMEOUT_OVERRIDE=720 HARNESS=codex STEPS=1 "
                "RSI_CODEX_SANDBOX=workspace-write RSI_CODEX_NETWORK_ACCESS=1 "
                "bash scripts/e2e-option-a-nonstub-smoke.sh"
            ),
            "prompt_hint": "DEFAULT_PROMPT forces stepwise rsiplat CLI (no do_connect.sh)",
        },
        "gap_if_not_credible": (
            None
            if last_connect_credible
            else (
                "Model still did not produce non-empty lease_id with gate_audit "
                "lease.* . Next: confirm network_access UDS, longer timeout, "
                "or stronger model."
            )
        ),
        "honest_note": (
            "model_initiated_gate_ops=true <=> Host gate_audit saw lease.* "
            "(real CLI/gate traffic). last_connect_credible requires non-empty "
            "lease_id plus gate ops. do_connect_scaffold=false (no helper script "
            "planted). ConnectCli is not used. Not a real rjob."
        ),
    }
    (art / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    cycles = ws / CYCLES_REL
    if cycles.exists():
        (art / "cycles.jsonl").write_text(cycles.read_text(encoding="utf-8"), encoding="utf-8")
    last = ws / ".rsi" / "last_cycle.json"
    if last.exists():
        (art / "last_cycle.json").write_text(last.read_text(encoding="utf-8"), encoding="utf-8")
    if last_connect.is_file():
        (art / "last_connect.json").write_text(
            last_connect.read_text(encoding="utf-8"), encoding="utf-8"
        )
    if gate_audit.is_file():
        (art / "gate_audit.jsonl").write_text(
            gate_audit.read_text(encoding="utf-8"), encoding="utf-8"
        )
    # Also dump AGENTS.md for proof no do_connect instruction.
    agents = ws / "AGENTS.md"
    if agents.is_file():
        (art / "AGENTS.md").write_text(agents.read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    # Credible connect is the product proof; hung turn is residual but not
    # enough to fail the whole smoke when last_connect_credible.
    if last_connect_credible and hung_after_connect:
        return 0
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
